//! The turn pipeline: endpointed audio in, spoken reply out, fully instrumented.
//!
//! This is what `voice_to_voice_ms` is measured on. The stage marks correspond
//! exactly to §7's required breakdown, and they are taken at the moments the
//! brief defines rather than at whatever was convenient.
//!
//! ```text
//!   audio ──▶ ASR ──▶ LLM (streaming) ──▶ clause splitter ──▶ TTS ──▶ sink
//!     t0        │            │                   │             │       │
//! vad_endpoint  ▼            ▼                   ▼             ▼       ▼
//!           asr_final  llm_first_token    (first clause)  tts_first  audio_out
//! ```
//!
//! # Ablation is a config, not a branch
//!
//! Every row of the §7 ablation table is a [`PipelineConfig`], not a separate
//! code path. That matters for the honesty of the comparison: the baseline and
//! the optimised run go through the same functions, on the same machine, in the
//! same session, differing only in flags. A hand-written "slow version" would be
//! a straw man, and §7 explicitly asks for a baseline a competent person would
//! actually write.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::asr::{AsrHandle, AsrJob};
use crate::clause::{ClauseConfig, ClauseSplitter};
use crate::llm::{Conversation, LlmClient, LlmEvent};
use crate::metrics::{InputSource, Mode, TurnRecord, TurnTimer};
use crate::tts::{Clip, TtsClient};

/// Where synthesised audio goes, and — critically — the place the stop
/// timestamp for `voice_to_voice_ms` is taken.
///
/// §7: the clock stops when "the first audio sample of the reply is handed to
/// the output device". Implementations take that mark on the first `push`.
pub trait AudioSink: Send {
    /// Hand a clip to the output. Returns the instant the first sample of this
    /// turn crossed into the device buffer, if this was the first clip.
    fn push(&mut self, clip: &Clip) -> Option<Instant>;
    fn finish(&mut self) {}
}

/// Collects audio into a buffer instead of a speaker. Used by the replay
/// harness (§7 requires a repeatable replay path alongside live turns) and by
/// the offline proof runs, which need a WAV artifact.
#[derive(Default)]
pub struct BufferSink {
    pub pcm: Vec<f32>,
    pub sample_rate: u32,
    first_push: Option<Instant>,
}

impl AudioSink for BufferSink {
    fn push(&mut self, clip: &Clip) -> Option<Instant> {
        let first = self.first_push.is_none();
        if first {
            self.first_push = Some(Instant::now());
            self.sample_rate = clip.sample_rate;
        }
        self.pcm.extend_from_slice(&clip.pcm);
        if first { self.first_push } else { None }
    }
}

/// Which optimisations are enabled. One instance per ablation row.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub mode: Mode,
    /// Clause policy. `ClauseConfig::whole_reply_baseline()` reproduces the §7
    /// baseline where TTS may not start until the LLM has finished.
    pub clause: ClauseConfig,
    /// Cap on conversation history, bounding prefill growth across a session.
    pub max_history_turns: usize,
    /// Emit a partial transcript during speech rather than only at the
    /// endpoint. Cheap with a CTC head; see `asr.rs`.
    pub streaming_asr: bool,
    pub vad_hangover: Duration,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            mode: Mode::CpuLlamaCpp,
            clause: ClauseConfig::default(),
            max_history_turns: 8,
            streaming_asr: true,
            vad_hangover: Duration::from_millis(320),
        }
    }
}

impl PipelineConfig {
    /// The §7 baseline: whole-utterance ASR, non-streaming TTS.
    pub fn baseline() -> Self {
        Self {
            mode: Mode::BaselineHfFp16,
            clause: ClauseConfig::whole_reply_baseline(),
            streaming_asr: false,
            ..Default::default()
        }
    }
}

/// What a completed turn produced, beyond the timing record.
pub struct TurnOutcome {
    pub record: TurnRecord,
    pub reply_text: String,
    pub clips: Vec<Clip>,
    pub n_clauses: usize,
}

pub struct Pipeline {
    asr: AsrHandle,
    llm: LlmClient,
    tts: Arc<TtsClient>,
    convo: Conversation,
    cfg: PipelineConfig,
    turn_index: u32,
}

impl Pipeline {
    pub fn new(asr: AsrHandle, llm: LlmClient, tts: TtsClient,
               system_prompt: &str, cfg: PipelineConfig) -> Self {
        let convo = Conversation::new(system_prompt, cfg.max_history_turns);
        Self { asr, llm, tts: Arc::new(tts), convo, cfg, turn_index: 0 }
    }

    pub fn conversation(&self) -> &Conversation { &self.convo }
    pub fn reset_conversation(&mut self) { self.convo.clear(); }
    pub fn config(&self) -> &PipelineConfig { &self.cfg }

    /// Run one turn on already-endpointed audio.
    ///
    /// `audio` is 16 kHz mono. The caller has already decided speech ended —
    /// that decision is the VAD's, and it is `t0`.
    pub async fn run_turn(
        &mut self,
        audio: &[f32],
        input_source: InputSource,
        sink: &mut dyn AudioSink,
        cancel: CancellationToken,
    ) -> Result<TurnOutcome> {
        let hangover = self.cfg.vad_hangover;
        self.run_turn_at(audio, input_source, sink, cancel, Instant::now(), hangover)
            .await
    }

    /// Same, but with the endpoint instant supplied by the caller.
    ///
    /// The live path needs this: the VAD reports the endpoint from another
    /// thread, so `Instant::now()` here would already be late by the channel
    /// delivery time and would understate every latency.
    pub async fn run_turn_at(
        &mut self,
        audio: &[f32],
        input_source: InputSource,
        sink: &mut dyn AudioSink,
        cancel: CancellationToken,
        endpoint_at: Instant,
        hangover: std::time::Duration,
    ) -> Result<TurnOutcome> {
        self.run_turn_speculative(audio, input_source, sink, cancel,
                                  endpoint_at, hangover, None).await
    }

    /// The full form: optionally consume an ASR encode that was started
    /// *before* the endpoint.
    ///
    /// This is what `cfg.streaming_asr` actually is. §7 starts the clock at
    /// the VAD's end-of-speech event, which fires a full hangover window
    /// (default 320 ms) after the talker went quiet. The endpointer announces
    /// the first silent frame (`VadEvent::SilenceCandidate`); the caller
    /// submits the audio-so-far to the ASR worker at that moment and hands the
    /// pending job in here. The encode (~170–210 ms at RTF 0.058) runs inside
    /// the hangover — a window the metric deliberately does not count, because
    /// the user is not waiting yet — so `asr_final` lands a channel-hop after
    /// t0 instead of a full encode after it.
    ///
    /// Two honesty rules enforced here:
    /// * If the speculative job was superseded or failed, the utterance is
    ///   re-encoded from scratch and the turn pays full price — the fallback
    ///   is measured, not hidden.
    /// * `mark_asr_final` still stamps the instant the transcript was actually
    ///   in hand (never earlier than t0), so a slow speculative encode that
    ///   outlives the hangover shows up in `stage_asr_ms` honestly.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_turn_speculative(
        &mut self,
        audio: &[f32],
        input_source: InputSource,
        sink: &mut dyn AudioSink,
        cancel: CancellationToken,
        endpoint_at: Instant,
        hangover: std::time::Duration,
        pre_asr: Option<AsrJob>,
    ) -> Result<TurnOutcome> {
        let mut timer = TurnTimer::start_at(
            self.turn_index, self.cfg.mode, input_source, hangover, endpoint_at);
        self.turn_index += 1;

        // ---- ASR ---------------------------------------------------------
        let transcript = match pre_asr {
            Some(job) if self.cfg.streaming_asr => match job.wait().await {
                Ok(t) => t,
                Err(e) => {
                    // Superseded or failed: encode fresh and eat the latency.
                    tracing::debug!("speculative ASR fell through: {e:#}");
                    self.asr.submit(audio.to_vec(), false).wait().await?
                }
            },
            // A job was handed in but this configuration row has streaming
            // disabled: ignore it and encode after t0, as the row demands.
            _ => self.asr.submit(audio.to_vec(), false).wait().await?,
        };
        timer.mark_asr_final(&transcript);

        if transcript.trim().is_empty() {
            // Nothing was said. Not a latency sample: `complete` stays false.
            return Ok(TurnOutcome {
                record: timer.finish(), reply_text: String::new(),
                clips: Vec::new(), n_clauses: 0,
            });
        }

        // ---- LLM (streaming) --------------------------------------------
        let messages = self.convo.messages_for(&transcript);
        let (tx, mut rx) = mpsc::channel::<LlmEvent>(256);
        let llm_cancel = cancel.clone();

        // The LLM client borrows &self, so run it as a local task rather than
        // spawning: this keeps the borrow checker happy without cloning the
        // client per turn, and the pipeline is single-turn anyway.
        let llm_fut = self.llm.stream(&messages, tx, llm_cancel);

        let mut splitter = ClauseSplitter::new(self.cfg.clause);
        let clips: Arc<Mutex<Vec<Clip>>> = Arc::new(Mutex::new(Vec::new()));
        let tts = self.tts.clone();

        let consumer = async {
            let mut reply = String::new();
            let mut first_token_seen = false;
            let mut pending: Vec<String> = Vec::new();
            let mut marks = Marks::default();

            while let Some(ev) = rx.recv().await {
                match ev {
                    LlmEvent::Token(t) => {
                        if !first_token_seen {
                            first_token_seen = true;
                            marks.llm_first_token = Some(Instant::now());
                        }
                        reply.push_str(&t);
                        for c in splitter.push(&t) {
                            pending.push(c);
                        }
                    }
                    LlmEvent::Done { .. } => {
                        if let Some(tail) = splitter.finish() {
                            pending.push(tail);
                        }
                        break;
                    }
                    LlmEvent::Cancelled { partial, .. } => {
                        reply = partial;
                        marks.cancelled = true;
                        break;
                    }
                    LlmEvent::Error(e) => {
                        marks.error = Some(e);
                        break;
                    }
                }

                // Synthesise and play out whatever clauses are ready, in order.
                // Doing this inside the token loop is the whole point: clause 1
                // reaches the speaker while the LLM is still decoding clause 2.
                for text in pending.drain(..) {
                    if cancel.is_cancelled() { marks.cancelled = true; break; }
                    if let Some(clip) = tts.synth(&text, &cancel).await? {
                        if marks.tts_first_chunk.is_none() {
                            marks.tts_first_chunk = Some(Instant::now());
                        }
                        if let Some(t) = sink.push(&clip) {
                            marks.audio_out.get_or_insert(t);
                        }
                        clips.lock().unwrap().push(clip);
                    }
                }
            }

            // Drain any clause that completed on the final token.
            for text in pending.drain(..) {
                if cancel.is_cancelled() { marks.cancelled = true; break; }
                if let Some(clip) = tts.synth(&text, &cancel).await? {
                    if marks.tts_first_chunk.is_none() {
                        marks.tts_first_chunk = Some(Instant::now());
                    }
                    if let Some(t) = sink.push(&clip) {
                        marks.audio_out.get_or_insert(t);
                    }
                    clips.lock().unwrap().push(clip);
                }
            }
            Ok::<_, anyhow::Error>((reply, marks, splitter.clauses_emitted()))
        };

        let (_ttft, (reply, marks, n_clauses)) = tokio::try_join!(
            async { llm_fut.await.map_err(anyhow::Error::from) },
            consumer,
        )?;

        // Transfer the captured instants onto the timer. These MUST be the
        // `_at` variants: the marks were taken inside the concurrent consumer,
        // and re-stamping them with `Instant::now()` here would give every
        // stage the join time and collapse the whole breakdown to zeros.
        if let Some(t) = marks.llm_first_token { timer.mark_llm_first_token_at(t); }
        if let Some(t) = marks.tts_first_chunk { timer.mark_tts_first_chunk_at(t); }
        if let Some(t) = marks.audio_out { timer.mark_audio_out_at(t); }
        timer.llm_text = reply.clone();
        timer.barged_in = marks.cancelled;

        if let Some(e) = marks.error {
            anyhow::bail!("LLM error during turn: {e}");
        }

        sink.finish();
        if !marks.cancelled && !reply.trim().is_empty() {
            self.convo.push_turn(transcript, reply.clone());
        }

        let clips = std::mem::take(&mut *clips.lock().unwrap());
        Ok(TurnOutcome { record: timer.finish(), reply_text: reply, clips, n_clauses })
    }
}

#[derive(Default)]
struct Marks {
    llm_first_token: Option<Instant>,
    tts_first_chunk: Option<Instant>,
    audio_out: Option<Instant>,
    cancelled: bool,
    error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tts::Clip;

    fn clip(n: usize) -> Clip {
        Clip { pcm: vec![0.1; n], sample_rate: 24_000, synth_ms: 1.0,
               round_trip_ms: 2.0, text: "x".into() }
    }

    #[test]
    fn buffer_sink_marks_only_the_first_push() {
        // The stop timestamp must be taken once per turn, on the first sample —
        // not refreshed by later clauses, which would report the *last* clause's
        // time and make long replies look fast.
        let mut s = BufferSink::default();
        assert!(s.push(&clip(10)).is_some(), "first push must mark");
        assert!(s.push(&clip(10)).is_none(), "later pushes must not re-mark");
        assert!(s.push(&clip(10)).is_none());
        assert_eq!(s.pcm.len(), 30, "all audio must still accumulate");
        assert_eq!(s.sample_rate, 24_000);
    }

    #[test]
    fn baseline_config_disables_both_streaming_optimisations() {
        let b = PipelineConfig::baseline();
        assert!(!b.streaming_asr);
        assert_eq!(b.mode, Mode::BaselineHfFp16);
        // Whole-reply clause policy: nothing may be emitted mid-stream.
        let mut sp = ClauseSplitter::new(b.clause);
        assert!(sp.push("पहला वाक्य। दूसरा वाक्य।").is_empty(),
                "baseline must not synthesise before the reply completes");
        assert!(sp.finish().is_some());
    }

    #[test]
    fn optimised_config_emits_a_first_clause_early() {
        let c = PipelineConfig::default();
        assert!(c.streaming_asr);
        let mut sp = ClauseSplitter::new(c.clause);
        let out = sp.push("नमस्ते! और बताओ क्या हाल है।");
        assert!(!out.is_empty(), "optimised config must emit clause 1 mid-stream");
    }

    #[test]
    fn default_hangover_matches_the_vad_default() {
        // metrics::end_of_speech_inclusive_ms adds this, so a mismatch between
        // the pipeline and the VAD would silently corrupt the honest number.
        assert_eq!(PipelineConfig::default().vad_hangover,
                   Duration::from_millis(crate::vad::VadConfig::default().hangover_ms as u64));
    }
}
