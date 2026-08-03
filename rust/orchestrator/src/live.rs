//! The live spoken conversation loop: microphone in, speaker out, nothing typed.
//!
//! This is what G1 requires ("no text typed by the user") and what G4's barge-in
//! is measured on with real audio.
//!
//! # Threading, and why it is shaped this way
//!
//! Two `cpal` objects here are **not `Send`** on CoreAudio — a stream must stay
//! on the thread that created it. That single constraint dictates the layout:
//!
//! ```text
//!   VAD thread (std::thread)          main task (tokio)
//!   ─────────────────────────         ─────────────────────────
//!   owns MicCapture                   owns SpeakerOutput
//!   owns SileroVad + Endpointer       owns Pipeline
//!         │                                 │
//!         └── mpsc<TurnEvent> ─────────────►│
//!         ◄───── SpeakerSink (Send, Clone) ─┘
//! ```
//!
//! The VAD loop must keep running *while* a turn is being generated — otherwise
//! nothing would notice the user interrupting. Putting it on its own thread
//! rather than interleaving it with `run_turn().await` is what makes barge-in
//! possible at all: the detector never stops, even while the pipeline is busy.
//!
//! # Why the VAD gets a dedicated thread rather than a tokio task
//!
//! It runs every 32 ms and must not be starved by the pipeline's CPU-bound ASR
//! and TTS work. A tokio worker doing a 1.2 s ASR pass would delay a VAD poll on
//! the same runtime, and a delayed poll is a delayed barge-in.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::asr::{AsrHandle, AsrJob};
use crate::audio::{MicCapture, SpeakerOutput, SpeakerSink};
use crate::metrics::{summarize, InputSource, MetricsWriter};
use crate::pipeline::Pipeline;
use crate::vad::{Endpointer, SileroVad, VadConfig, VadEvent};
use crate::VAD_FRAME_SAMPLES;

/// What the VAD thread reports to the conversation loop.
pub enum TurnEvent {
    /// Sustained speech began — useful only for the UI.
    SpeechStart,
    /// End of speech, carrying the captured utterance at 16 kHz.
    Utterance {
        audio: Vec<f32>,
        /// The hangover the VAD waited out, needed for
        /// `end_of_speech_inclusive_ms`.
        hangover: Duration,
        /// Taken the instant the endpoint fired — **this is t0**. It is passed
        /// across the channel rather than re-taken on the far side, because
        /// channel delivery is not free and re-stamping would silently shave
        /// milliseconds off every measurement.
        endpoint_at: Instant,
        /// A speculative ASR encode submitted at silence onset, if streaming
        /// ASR is enabled. Usually already finished by the time the endpoint
        /// confirms — that is the entire point.
        pre_asr: Option<AsrJob>,
    },
    /// The user started talking over the assistant.
    BargeIn { at: Instant },
    Error(String),
}

/// Longest utterance we will buffer, to bound memory if the VAD never endpoints
/// (a stuck microphone, a noisy room). 30 s at 16 kHz.
const MAX_UTTERANCE_SAMPLES: usize = 16_000 * 30;

/// Spawn the capture + VAD thread. Returns the event stream.
///
/// `vad_model` is the Silero ONNX path. `sink` is used only to ask whether the
/// assistant is currently speaking, which switches the endpointer into barge-in
/// mode. `asr` enables speculative encoding: at the first silent frame the
/// audio-so-far is submitted, so the transcript is (usually) ready when the
/// endpoint confirms a hangover later. `None` disables speculation.
pub fn spawn_vad_thread(
    vad_model: std::path::PathBuf,
    input_device: Option<String>,
    cfg: VadConfig,
    sink: SpeakerSink,
    asr: Option<AsrHandle>,
) -> (mpsc::Receiver<TurnEvent>, std::thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::channel(32);

    let handle = std::thread::Builder::new()
        .name("vad".into())
        .spawn(move || {
            let mic = match MicCapture::open(input_device.as_deref()) {
                Ok(m) => m,
                Err(e) => {
                    let _ = tx.blocking_send(TurnEvent::Error(format!("mic: {e:#}")));
                    return;
                }
            };
            let mut vad = match SileroVad::new(&vad_model) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.blocking_send(TurnEvent::Error(format!("vad: {e:#}")));
                    return;
                }
            };
            tracing::info!(
                "mic: {} ({} Hz, {} ch) -> 16 kHz mono",
                mic.device_name(), mic.device_rate(), mic.channels()
            );

            let mut ep = Endpointer::new(cfg);
            let mut frame = vec![0.0f32; VAD_FRAME_SAMPLES];
            let mut utterance: Vec<f32> = Vec::with_capacity(MAX_UTTERANCE_SAMPLES);
            let mut collecting = false;
            // The in-flight speculative encode for the current pause, if any.
            let mut pending_asr: Option<AsrJob> = None;

            loop {
                if !mic.read_frame(&mut frame) {
                    // Not a full frame yet. Sleep for well under one frame so we
                    // never fall behind: partial frames are refused rather than
                    // zero-padded (see MicCapture::read_frame).
                    std::thread::sleep(Duration::from_millis(4));
                    continue;
                }

                let prob = match vad.frame_probability(&frame) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = tx.blocking_send(TurnEvent::Error(format!("vad: {e:#}")));
                        return;
                    }
                };

                if collecting && utterance.len() < MAX_UTTERANCE_SAMPLES {
                    utterance.extend_from_slice(&frame);
                }

                let assistant_speaking = sink.is_playing();
                match ep.push(prob, assistant_speaking) {
                    Some(VadEvent::SpeechStart) => {
                        collecting = true;
                        utterance.clear();
                        pending_asr = None;
                        // Seed with the frame that triggered the decision, so
                        // the first phoneme is not clipped off the transcript.
                        utterance.extend_from_slice(&frame);
                        let _ = tx.blocking_send(TurnEvent::SpeechStart);
                    }
                    Some(VadEvent::SilenceCandidate) => {
                        // Speculative ASR: encode what we have, during the
                        // hangover the metric does not count. The snapshot
                        // clone is ~100–400 KB and takes tens of µs — cheap
                        // enough for a thread that has 32 ms per frame.
                        if let (Some(h), true) = (&asr, collecting) {
                            pending_asr =
                                Some(h.submit(utterance.clone(), true));
                        }
                    }
                    Some(VadEvent::SilenceAbort) => {
                        // The pause was a breath. Whatever we started encoding
                        // is a prefix of an utterance that is still growing.
                        pending_asr = None;
                    }
                    Some(VadEvent::BargeIn) => {
                        // Flush the speaker from *this* thread, immediately.
                        // Waiting to do it on the consumer side would add a
                        // channel hop to the one path where latency is the gate.
                        sink.flush();
                        collecting = true;
                        utterance.clear();
                        pending_asr = None;
                        utterance.extend_from_slice(&frame);
                        let _ = tx.blocking_send(TurnEvent::BargeIn { at: Instant::now() });
                    }
                    Some(VadEvent::SpeechEnd { hangover, .. }) => {
                        let endpoint_at = Instant::now();
                        collecting = false;
                        if utterance.len() > VAD_FRAME_SAMPLES {
                            let audio = std::mem::take(&mut utterance);
                            utterance = Vec::with_capacity(MAX_UTTERANCE_SAMPLES);
                            if tx.blocking_send(TurnEvent::Utterance {
                                audio, hangover, endpoint_at,
                                pre_asr: pending_asr.take(),
                            }).is_err() {
                                return; // consumer gone
                            }
                        } else {
                            pending_asr = None;
                        }
                    }
                    None => {}
                }
            }
        })
        .expect("spawn vad thread");

    (rx, handle)
}

/// Run a live spoken conversation until `max_turns` completed turns or Ctrl-C.
pub async fn converse(
    mut pipe: Pipeline,
    speaker: SpeakerOutput,
    mut events: mpsc::Receiver<TurnEvent>,
    mut writer: MetricsWriter,
    max_turns: usize,
) -> Result<()> {
    let sink = speaker.sink();
    println!("  speaker: {}", speaker.device_name());
    println!("\n  listening — speak Hindi. Ctrl-C to stop.\n");

    let mut records = Vec::new();
    let mut turn = 0usize;
    // Held across iterations so a barge-in arriving mid-generation can cancel
    // the turn that is actually in flight.
    let mut cancel = CancellationToken::new();

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("\n  stopping.");
                break;
            }
            ev = events.recv() => {
                let Some(ev) = ev else { break };
                match ev {
                    TurnEvent::Error(e) => {
                        anyhow::bail!("capture/VAD failed: {e}");
                    }
                    TurnEvent::SpeechStart => {
                        print!("  ● listening ...\r");
                        use std::io::Write;
                        let _ = std::io::stdout().flush();
                    }
                    TurnEvent::BargeIn { .. } => {
                        // The VAD thread already flushed the speaker. Cancelling
                        // here aborts the in-flight LLM request server-side by
                        // dropping the response body (see llm.rs).
                        cancel.cancel();
                        println!("  ⏹  interrupted — cancelled generation");
                    }
                    TurnEvent::Utterance { audio, hangover, endpoint_at, pre_asr } => {
                        sink.reset_mark();
                        cancel = CancellationToken::new();

                        let secs = audio.len() as f64 / 16_000.0;
                        print!("  ⧗ {secs:.1}s captured, thinking ...\r");
                        use std::io::Write;
                        let _ = std::io::stdout().flush();

                        let mut turn_sink = sink.clone();
                        let outcome = pipe.run_turn_speculative(
                            &audio, InputSource::LiveMic, &mut turn_sink,
                            cancel.clone(), endpoint_at, hangover, pre_asr,
                        ).await;

                        match outcome {
                            Ok(o) => {
                                let v2v = o.record.voice_to_voice_ms.unwrap_or(f64::NAN);
                                println!("  [{:>2}] {:>7.0} ms  «{}»  →  {}",
                                    turn + 1, v2v,
                                    o.record.asr_text.chars().take(38).collect::<String>(),
                                    o.reply_text.chars().take(46).collect::<String>()
                                        .replace('\n', " "));
                                writer.write(&o.record)?;
                                records.push(o.record);
                                turn += 1;
                            }
                            Err(e) => println!("  turn failed: {e:#}"),
                        }

                        if max_turns > 0 && turn >= max_turns {
                            println!("\n  reached {max_turns} turns.");
                            break;
                        }
                    }
                }
            }
        }
    }

    let s = summarize(&records);
    println!("\n── live session ────────────────────────────────────────────");
    println!("  turns          : {} (excluded: {} incomplete, {} barge-in)",
             s.n, s.n_excluded_incomplete, s.n_excluded_bargein);
    if s.n > 0 {
        println!("  voice_to_voice : p50 {:.0} ms   p95 {:.0} ms",
                 s.p50.unwrap_or(f64::NAN), s.p95.unwrap_or(f64::NAN));
        println!("  incl. hangover : p50 {:.0} ms",
                 s.p50_end_of_speech_inclusive.unwrap_or(f64::NAN));
        println!("  stages (mean)  : ASR {:.0}  LLM {:.0}  TTS {:.0}  playout {:.0}",
                 s.mean_stage_asr_ms.unwrap_or(f64::NAN),
                 s.mean_stage_llm_ms.unwrap_or(f64::NAN),
                 s.mean_stage_tts_ms.unwrap_or(f64::NAN),
                 s.mean_stage_playout_ms.unwrap_or(f64::NAN));
    }
    println!("  raw            : {}", writer.path().display());
    Ok(())
}

/// Load the Silero model path, defaulting to the repo layout.
pub fn default_vad_model() -> std::path::PathBuf {
    std::path::PathBuf::from("models/onnx/silero/silero_vad.onnx")
}

/// Build a pipeline for the live loop from the usual component paths.
pub fn ensure_models(vad: &std::path::Path, asr: &std::path::Path) -> Result<()> {
    anyhow::ensure!(vad.exists(), "missing {} — run: make models", vad.display());
    anyhow::ensure!(asr.exists(), "missing {} — run: make models", asr.display());
    Ok(())
}

/// Convenience wrapper so `main` does not need to know the thread layout.
pub struct LiveHandles {
    pub events: mpsc::Receiver<TurnEvent>,
    pub _vad: std::thread::JoinHandle<()>,
    pub speaker: SpeakerOutput,
}

pub fn start_audio(
    vad_model: std::path::PathBuf,
    input_device: Option<String>,
    output_device: Option<String>,
    cfg: VadConfig,
    tts_rate: u32,
    asr: Option<AsrHandle>,
) -> Result<LiveHandles> {
    let speaker = SpeakerOutput::open(output_device.as_deref(), tts_rate)
        .context("opening the output device")?;
    let (events, vad) =
        spawn_vad_thread(vad_model, input_device, cfg, speaker.sink(), asr);
    Ok(LiveHandles { events, _vad: vad, speaker })
}

/// Kept so callers can hold the sink without importing `audio`.
pub type Sink = Arc<SpeakerSink>;
