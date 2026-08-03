//! Voice activity detection and endpointing.
//!
//! Two separable pieces, deliberately kept apart:
//!
//! * [`SileroVad`] — the ONNX model. Turns 512-sample frames into a speech
//!   probability. Needs the model file and a runtime.
//! * [`Endpointer`] — the state machine that turns a *stream* of probabilities
//!   into the discrete events the rest of the pipeline reacts to. Pure logic,
//!   no I/O, no model, and therefore exhaustively unit-testable by feeding it
//!   synthetic probability sequences.
//!
//! The split matters because the endpointer is where the latency and the
//! barge-in behaviour actually live, and testing it must not require a GPU, a
//! microphone, or a 2 MB model download.
//!
//! # This is where `voice_to_voice_ms` starts
//!
//! [`VadEvent::SpeechEnd`] is t0 for the headline metric. It carries the
//! hangover it waited out, so [`crate::metrics`] can report both the
//! machine-side span and the human-perceived one without re-deriving it.

use std::time::Duration;

use crate::{MODEL_SAMPLE_RATE, VAD_FRAME_SAMPLES};

/// Milliseconds of audio in one VAD frame (512 samples @ 16 kHz = 32 ms).
pub const FRAME_MS: u32 = (VAD_FRAME_SAMPLES as u32 * 1000) / MODEL_SAMPLE_RATE;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadConfig {
    /// Probability at or above which a frame counts as speech.
    pub speech_threshold: f32,
    /// Probability below which a frame counts as silence. Kept strictly under
    /// `speech_threshold` on purpose — see the note on hysteresis below.
    pub silence_threshold: f32,
    /// Speech must persist this long before a turn is considered started.
    /// Rejects door slams, keyboard clicks and lip smacks.
    pub min_speech_ms: u32,
    /// Silence must persist this long before end-of-speech fires. This is the
    /// single biggest tunable in perceived responsiveness.
    pub hangover_ms: u32,
    /// During assistant playback, speech must persist this long to count as a
    /// barge-in. Shorter than `min_speech_ms`: interrupting must feel instant.
    pub bargein_speech_ms: u32,
    /// Probability threshold used while the assistant is speaking. Raised above
    /// `speech_threshold` because the assistant's own audio leaks into an open
    /// microphone; see the acoustic-echo note on [`Endpointer`].
    pub bargein_threshold: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.5,
            silence_threshold: 0.35,
            min_speech_ms: 96,      // 3 frames
            // 320 ms is the compromise this project settled on. Below ~250 ms
            // the VAD clips people mid-sentence on the natural pauses Hindi has
            // around conjunctions; above ~450 ms the assistant feels sluggish
            // regardless of how fast the models are. It is charged honestly to
            // `end_of_speech_inclusive_ms` rather than hidden.
            hangover_ms: 320,
            bargein_speech_ms: 64,  // 2 frames
            bargein_threshold: 0.65,
        }
    }
}

/// Events the endpointer emits. Exactly one per call at most.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VadEvent {
    /// Sustained speech began. Start streaming ASR.
    SpeechStart,
    /// The first silent frame after speech: the hangover countdown has begun.
    /// **This is the speculative-ASR trigger** — everything between this event
    /// and [`VadEvent::SpeechEnd`] is time §7's clock does not count, so an
    /// encode started here is (almost) free. It is a *candidate* only: speech
    /// may resume, in which case [`VadEvent::SilenceAbort`] follows.
    SilenceCandidate,
    /// Speech resumed before the hangover elapsed — the pause was a breath,
    /// not an endpoint. Any speculative work started at the candidate is
    /// stale and must be discarded.
    SilenceAbort,
    /// Sustained silence after speech. **This is t0 for `voice_to_voice_ms`.**
    SpeechEnd {
        /// How long the endpointer sat in silence before deciding. The user
        /// perceived this as part of the wait.
        hangover: Duration,
        /// Duration of the speech segment that just ended.
        speech_duration: Duration,
    },
    /// The user started talking while the assistant was talking. Cancel
    /// generation, flush audio, drop the TTS queue.
    BargeIn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Silence,
    /// Speech detected but not yet sustained past `min_speech_ms`.
    MaybeSpeech,
    Speech,
    /// Silence detected but not yet sustained past `hangover_ms`.
    MaybeEnd,
}

/// Turns a stream of per-frame speech probabilities into turn boundaries.
///
/// # Hysteresis
///
/// Two thresholds rather than one. With a single threshold, a probability
/// hovering around it produces a burst of spurious start/end events — and every
/// spurious `SpeechEnd` is a wasted LLM request and a wrongly-recorded latency
/// sample. Requiring the signal to fall to `silence_threshold` before believing
/// silence, having risen to `speech_threshold` to believe speech, makes the
/// decision stable in exactly the ambiguous region.
///
/// # Acoustic echo, stated plainly
///
/// Barge-in over open laptop speakers is genuinely hard: the microphone hears
/// the assistant, and without acoustic echo cancellation the VAD cannot tell
/// the assistant's voice from the user's. This project does **not** implement
/// AEC. It raises the threshold during playback (`bargein_threshold`), which
/// helps but does not solve it. The honest position, recorded in `RESULTS.md`:
/// barge-in is measured with headphones or a virtual loopback, and the
/// open-speaker case is a known limitation rather than a solved problem.
#[derive(Debug, Clone)]
pub struct Endpointer {
    cfg: VadConfig,
    state: State,
    /// Consecutive ms in the condition that could cause the next transition.
    pending_ms: u32,
    /// Length of the current speech segment.
    speech_ms: u32,
    frames_seen: u64,
}

impl Endpointer {
    pub fn new(cfg: VadConfig) -> Self {
        Self { cfg, state: State::Silence, pending_ms: 0, speech_ms: 0, frames_seen: 0 }
    }

    pub fn config(&self) -> &VadConfig { &self.cfg }
    pub fn frames_seen(&self) -> u64 { self.frames_seen }
    pub fn in_speech(&self) -> bool {
        matches!(self.state, State::Speech | State::MaybeEnd)
    }

    /// Reset between turns, leaving configuration intact.
    pub fn reset(&mut self) {
        self.state = State::Silence;
        self.pending_ms = 0;
        self.speech_ms = 0;
    }

    /// Feed one frame's speech probability.
    ///
    /// `assistant_speaking` switches the endpointer into barge-in mode: the
    /// only event that can fire is [`VadEvent::BargeIn`], because a turn
    /// boundary is meaningless while the assistant holds the floor.
    pub fn push(&mut self, prob: f32, assistant_speaking: bool) -> Option<VadEvent> {
        self.frames_seen += 1;
        let dt = FRAME_MS;

        if assistant_speaking {
            // Barge-in is a one-shot transition per assistant turn. Once the
            // user has taken the floor, every further frame of their speech
            // must NOT re-fire the event: downstream, BargeIn cancels the LLM
            // request and flushes the audio queue, so re-firing it would issue
            // a cancel per 32 ms frame for as long as the user keeps talking.
            if matches!(self.state, State::Speech | State::MaybeEnd) {
                self.speech_ms += dt;
                return None;
            }
            if prob >= self.cfg.bargein_threshold {
                self.pending_ms += dt;
                if self.pending_ms >= self.cfg.bargein_speech_ms {
                    // Enter Speech directly: the user now has the floor, and the
                    // speech they are producing is the start of the next turn.
                    self.state = State::Speech;
                    self.speech_ms = self.pending_ms;
                    self.pending_ms = 0;
                    return Some(VadEvent::BargeIn);
                }
            } else {
                self.pending_ms = 0;
            }
            return None;
        }

        let is_speech = prob >= self.cfg.speech_threshold;
        let is_silence = prob < self.cfg.silence_threshold;

        match self.state {
            State::Silence => {
                if is_speech {
                    self.state = State::MaybeSpeech;
                    self.pending_ms = dt;
                    if self.pending_ms >= self.cfg.min_speech_ms {
                        self.state = State::Speech;
                        self.speech_ms = self.pending_ms;
                        self.pending_ms = 0;
                        return Some(VadEvent::SpeechStart);
                    }
                }
                None
            }
            State::MaybeSpeech => {
                if is_speech {
                    self.pending_ms += dt;
                    if self.pending_ms >= self.cfg.min_speech_ms {
                        self.state = State::Speech;
                        self.speech_ms = self.pending_ms;
                        self.pending_ms = 0;
                        return Some(VadEvent::SpeechStart);
                    }
                } else if is_silence {
                    // Was a transient. Discard it entirely.
                    self.state = State::Silence;
                    self.pending_ms = 0;
                }
                None
            }
            State::Speech => {
                self.speech_ms += dt;
                if is_silence {
                    self.state = State::MaybeEnd;
                    self.pending_ms = dt;
                    if self.pending_ms >= self.cfg.hangover_ms {
                        return Some(self.finish_speech());
                    }
                    // Announce the countdown so speculative ASR can start
                    // encoding during the hangover instead of after it.
                    return Some(VadEvent::SilenceCandidate);
                }
                None
            }
            State::MaybeEnd => {
                self.speech_ms += dt;
                if is_silence {
                    self.pending_ms += dt;
                    if self.pending_ms >= self.cfg.hangover_ms {
                        return Some(self.finish_speech());
                    }
                } else if is_speech {
                    // A pause, not the end. Crucially the hangover counter is
                    // reset, so a mid-sentence breath does not shorten the next
                    // real endpoint decision.
                    self.state = State::Speech;
                    self.pending_ms = 0;
                    return Some(VadEvent::SilenceAbort);
                }
                None
            }
        }
    }

    fn finish_speech(&mut self) -> VadEvent {
        let ev = VadEvent::SpeechEnd {
            hangover: Duration::from_millis(self.cfg.hangover_ms as u64),
            speech_duration: Duration::from_millis(
                self.speech_ms.saturating_sub(self.cfg.hangover_ms) as u64),
        };
        self.state = State::Silence;
        self.pending_ms = 0;
        self.speech_ms = 0;
        ev
    }
}

// ---------------------------------------------------------------------------
// ONNX model wrapper
// ---------------------------------------------------------------------------

/// Size of Silero v5's recurrent state: `[2, batch=1, 128]`.
const VAD_STATE_LEN: usize = 2 * 1 * 128;

/// `ort::Error` is not `Send + Sync`, so it cannot cross `?` into `anyhow`.
/// Flatten it to a message at the boundary.
fn ort_err(ctx: &'static str) -> impl FnOnce(ort::Error) -> anyhow::Error {
    move |e| anyhow::anyhow!("{ctx}: {e}")
}

/// Samples of trailing context Silero v5 requires *prepended* to each frame.
/// The ONNX graph's real input is `[batch, 64 + 512]`: the official Python
/// wrapper carries the last 64 samples of the previous frame and concatenates
/// them in front of the current one.
const VAD_CONTEXT_SAMPLES: usize = 64;

/// Silero VAD v5 over ONNX Runtime.
///
/// The graph is stateful in **two** ways, and both bit this project:
///
/// * It takes and returns a `[2, batch, 128]` LSTM state that must be threaded
///   through consecutive frames. Dropping it is an easy mistake — the model
///   still runs and still returns plausible probabilities — but it degrades to
///   a context-free energy detector.
/// * Each frame must be fed as `[64 context samples | 512 new samples]`. This
///   wrapper originally fed bare 512-sample frames; the model ran without
///   error and returned probabilities of **~0.001 on clear human speech**, so
///   the VAD was silently deaf. Nothing caught it for most of the project
///   because the replay harness bypasses the VAD entirely and no live session
///   had been run — it surfaced only when the barge-in cessation harness fed
///   real recorded speech through the real model and 30/30 trials failed to
///   fire. The regression test below now pins real-speech behaviour.
pub struct SileroVad {
    session: ort::session::Session,
    state: Vec<f32>,
    context: Vec<f32>,
    sample_rate: i64,
}

impl SileroVad {
    pub fn new(model_path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        use ort::session::builder::GraphOptimizationLevel;

        let mut builder = ort::session::Session::builder()
            .map_err(ort_err("creating ORT session builder"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("setting optimization level: {e}"))?
            // One thread: this runs every 32 ms on a 512-sample tensor, so
            // thread-pool wakeup costs more than the parallelism saves — and it
            // leaves cores free for the LLM, which is the actual bottleneck.
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!("setting intra threads: {e}"))?;

        let session = builder
            .commit_from_file(model_path.as_ref())
            .map_err(ort_err("loading Silero VAD model"))?;

        Ok(Self {
            session,
            state: vec![0.0; VAD_STATE_LEN],
            context: vec![0.0; VAD_CONTEXT_SAMPLES],
            sample_rate: MODEL_SAMPLE_RATE as i64,
        })
    }

    /// Reset the recurrent state and the inter-frame context. Call between
    /// turns/sessions, not between frames.
    pub fn reset(&mut self) {
        self.state.iter_mut().for_each(|v| *v = 0.0);
        self.context.iter_mut().for_each(|v| *v = 0.0);
    }

    /// Speech probability for exactly [`VAD_FRAME_SAMPLES`] samples at 16 kHz.
    pub fn frame_probability(&mut self, frame: &[f32]) -> anyhow::Result<f32> {
        use ort::value::Tensor;

        anyhow::ensure!(
            frame.len() == VAD_FRAME_SAMPLES,
            "Silero VAD v5 requires exactly {} samples per frame, got {}",
            VAD_FRAME_SAMPLES, frame.len()
        );

        // [context | frame], exactly as the official wrapper feeds the graph.
        let mut samples = Vec::with_capacity(VAD_CONTEXT_SAMPLES + frame.len());
        samples.extend_from_slice(&self.context);
        samples.extend_from_slice(frame);
        let input_len = samples.len() as i64;

        let input = Tensor::from_array((vec![1_i64, input_len], samples))
            .map_err(ort_err("building input tensor"))?;
        let state = Tensor::from_array((vec![2_i64, 1, 128], self.state.clone()))
            .map_err(ort_err("building state tensor"))?;
        // The graph declares `sr` as a 0-dimensional scalar.
        let sr = Tensor::from_array((Vec::<i64>::new(), vec![self.sample_rate]))
            .map_err(ort_err("building sr tensor"))?;

        let outputs = self
            .session
            .run(ort::inputs!["input" => input, "state" => state, "sr" => sr])
            .map_err(ort_err("running Silero VAD"))?;

        let (_, prob) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(ort_err("extracting VAD probability"))?;
        let prob = prob.first().copied().unwrap_or(0.0);

        let (_, new_state) = outputs["stateN"]
            .try_extract_tensor::<f32>()
            .map_err(ort_err("extracting VAD state"))?;
        anyhow::ensure!(
            new_state.len() == VAD_STATE_LEN,
            "unexpected VAD state length {} (want {VAD_STATE_LEN})", new_state.len()
        );
        self.state.copy_from_slice(new_state);
        // Carry the tail of this frame as the next frame's context.
        self.context
            .copy_from_slice(&frame[frame.len() - VAD_CONTEXT_SAMPLES..]);

        Ok(prob)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed a probability for `ms` milliseconds, collecting events.
    fn feed(ep: &mut Endpointer, prob: f32, ms: u32, playing: bool) -> Vec<VadEvent> {
        let mut out = Vec::new();
        for _ in 0..(ms / FRAME_MS).max(1) {
            if let Some(e) = ep.push(prob, playing) {
                out.push(e);
            }
        }
        out
    }

    #[test]
    fn frame_is_32ms_at_16khz() {
        assert_eq!(FRAME_MS, 32, "512 samples @ 16 kHz must be 32 ms");
    }

    #[test]
    fn a_normal_turn_produces_exactly_one_start_and_one_end() {
        let mut ep = Endpointer::new(VadConfig::default());
        let start = feed(&mut ep, 0.9, 1000, false);
        assert_eq!(start.len(), 1);
        assert!(matches!(start[0], VadEvent::SpeechStart));

        // Silence now announces itself (the speculative-ASR trigger) before
        // the endpoint confirms: exactly one candidate, then exactly one end.
        let end = feed(&mut ep, 0.05, 1000, false);
        assert_eq!(end.len(), 2, "candidate then end: {end:?}");
        assert!(matches!(end[0], VadEvent::SilenceCandidate));
        assert!(matches!(end[1], VadEvent::SpeechEnd { .. }));
    }

    #[test]
    fn speech_end_reports_the_hangover_it_waited_out() {
        // metrics.rs relies on this to compute end_of_speech_inclusive_ms.
        let cfg = VadConfig { hangover_ms: 320, ..Default::default() };
        let mut ep = Endpointer::new(cfg);
        feed(&mut ep, 0.9, 500, false);
        let ev = feed(&mut ep, 0.0, 1000, false);
        let end = ev.iter().find(|e| matches!(e, VadEvent::SpeechEnd { .. }));
        match end {
            Some(VadEvent::SpeechEnd { hangover, .. }) => {
                assert_eq!(*hangover, Duration::from_millis(320));
            }
            _ => panic!("expected SpeechEnd, got {ev:?}"),
        }
    }

    #[test]
    fn silence_candidate_fires_at_the_first_silent_frame_and_aborts_on_resume() {
        // The speculative-ASR contract: the candidate must arrive at the
        // *start* of the hangover (that is the whole window the encode gets),
        // and a resume must explicitly abort so stale work is discarded.
        let cfg = VadConfig::default();
        let mut ep = Endpointer::new(cfg);
        feed(&mut ep, 0.9, 500, false);

        let first_silent = ep.push(0.0, false);
        assert_eq!(first_silent, Some(VadEvent::SilenceCandidate),
                   "candidate must fire on the FIRST silent frame");

        // Speech resumes before the hangover elapses.
        feed(&mut ep, 0.0, cfg.hangover_ms - FRAME_MS * 3, false);
        let resumed = ep.push(0.9, false);
        assert_eq!(resumed, Some(VadEvent::SilenceAbort),
                   "resume must abort the candidate");

        // A second pause re-arms speculation, and this one completes.
        let ev = feed(&mut ep, 0.0, 1000, false);
        assert_eq!(ev.len(), 2, "{ev:?}");
        assert!(matches!(ev[0], VadEvent::SilenceCandidate));
        assert!(matches!(ev[1], VadEvent::SpeechEnd { .. }));
    }

    #[test]
    fn transient_click_does_not_start_a_turn() {
        // One loud frame (32 ms) is well under min_speech_ms=96.
        let mut ep = Endpointer::new(VadConfig::default());
        assert!(ep.push(0.99, false).is_none());
        let quiet = feed(&mut ep, 0.0, 500, false);
        assert!(quiet.is_empty(), "a 32 ms transient must not produce a turn: {quiet:?}");
    }

    #[test]
    fn mid_sentence_pause_does_not_end_the_turn() {
        // The failure this prevents: cutting a talker off at a natural pause,
        // which produces a truncated transcript and a wrong answer.
        let cfg = VadConfig::default();
        let mut ep = Endpointer::new(cfg);
        feed(&mut ep, 0.9, 600, false);
        // A pause shorter than the hangover: a candidate may fire, but never
        // a turn boundary.
        let during = feed(&mut ep, 0.0, cfg.hangover_ms - FRAME_MS * 2, false);
        assert!(!during.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })),
                "pause under hangover must not end the turn: {during:?}");
        // Speech resumes: the candidate is aborted, no second SpeechStart.
        let resumed = feed(&mut ep, 0.9, 300, false);
        assert!(!resumed.iter().any(|e| matches!(e, VadEvent::SpeechStart)),
                "resuming must not emit a second SpeechStart: {resumed:?}");
        assert!(ep.in_speech());
        // Now a real endpoint.
        let end = feed(&mut ep, 0.0, 1000, false);
        assert_eq!(end.iter()
                       .filter(|e| matches!(e, VadEvent::SpeechEnd { .. }))
                       .count(), 1);
    }

    #[test]
    fn hangover_timer_restarts_after_an_interrupted_pause() {
        // Subtle bug guard: if the pause counter were not reset when speech
        // resumes, a second short pause would fire an endpoint too early.
        let cfg = VadConfig::default();
        let mut ep = Endpointer::new(cfg);
        feed(&mut ep, 0.9, 300, false);
        feed(&mut ep, 0.0, cfg.hangover_ms - FRAME_MS, false); // almost fires
        feed(&mut ep, 0.9, 100, false);                        // speech returns
        let almost = feed(&mut ep, 0.0, cfg.hangover_ms - FRAME_MS, false);
        assert!(!almost.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })),
                "hangover must restart from zero, not resume: {almost:?}");
    }

    #[test]
    fn hysteresis_suppresses_flapping_in_the_ambiguous_band() {
        // Probabilities parked between the two thresholds must not generate
        // events in either direction.
        let cfg = VadConfig::default();
        let mut ep = Endpointer::new(cfg);
        feed(&mut ep, 0.9, 500, false);
        let mid = (cfg.speech_threshold + cfg.silence_threshold) / 2.0;
        let events = feed(&mut ep, mid, 2000, false);
        assert!(events.is_empty(), "ambiguous band must not end the turn: {events:?}");
        assert!(ep.in_speech());
    }

    #[test]
    fn barge_in_fires_fast_and_only_while_assistant_speaks() {
        let cfg = VadConfig::default();

        // Same audio, assistant silent: no barge-in (it's just a normal turn).
        let mut ep = Endpointer::new(cfg);
        let normal = feed(&mut ep, 0.9, cfg.bargein_speech_ms, false);
        assert!(!normal.iter().any(|e| matches!(e, VadEvent::BargeIn)));

        // Assistant speaking: measure how long until the event actually fires.
        let mut ep = Endpointer::new(cfg);
        let mut fired_after_ms = None;
        for i in 1..=32 {
            if let Some(VadEvent::BargeIn) = ep.push(0.9, true) {
                fired_after_ms = Some(i * FRAME_MS);
                break;
            }
        }
        let t = fired_after_ms.expect("barge-in never fired");
        assert!(
            t <= cfg.bargein_speech_ms + FRAME_MS,
            "barge-in took {t} ms, budget is {} ms",
            cfg.bargein_speech_ms + FRAME_MS
        );
    }

    #[test]
    fn barge_in_fires_once_per_assistant_turn_not_once_per_frame() {
        // Downstream, BargeIn cancels the in-flight LLM request and flushes the
        // audio queue. Re-firing it every 32 ms while the user keeps talking
        // would issue a storm of cancellations.
        let mut ep = Endpointer::new(VadConfig::default());
        let events = feed(&mut ep, 0.9, 2000, true);
        let n = events.iter().filter(|e| matches!(e, VadEvent::BargeIn)).count();
        assert_eq!(n, 1, "expected exactly one BargeIn over 2 s, got {n}: {events:?}");
    }

    #[test]
    fn quiet_assistant_playback_does_not_trigger_barge_in() {
        let cfg = VadConfig::default();
        let mut ep = Endpointer::new(cfg);
        // Below bargein_threshold (0.65) though above speech_threshold (0.5):
        // this models echo leakage, which must not be mistaken for the user.
        let ev = feed(&mut ep, 0.55, 2000, true);
        assert!(ev.is_empty(), "echo-level probability must not barge in: {ev:?}");
    }

    #[test]
    fn after_barge_in_the_user_holds_the_floor() {
        let cfg = VadConfig::default();
        let mut ep = Endpointer::new(cfg);
        feed(&mut ep, 0.9, 200, true);              // barge-in fires
        assert!(ep.in_speech(), "user speech continues into a new turn");
        // Now, with the assistant stopped, that speech must endpoint normally.
        let end = feed(&mut ep, 0.0, 1000, false);
        assert_eq!(end.iter()
                       .filter(|e| matches!(e, VadEvent::SpeechEnd { .. }))
                       .count(), 1,
                   "barged-in speech must still produce an endpoint: {end:?}");
    }

    /// Regression net for the bug that made the VAD deaf for most of the
    /// project: feeding bare 512-sample frames (no 64-sample context) makes
    /// Silero v5 return ~0.001 on clear human speech, silently. This test
    /// runs the REAL model on REAL recorded Hindi speech and requires it to
    /// (a) produce confident speech probabilities and (b) actually fire
    /// barge-in through the endpointer.
    ///
    /// It needs the model file and the recorded corpus, so it skips (loudly)
    /// on a clean clone before `make models` — but `make check` on the build
    /// machine runs it for real.
    #[test]
    fn real_speech_produces_confident_probabilities_and_fires_bargein() {
        let model = std::path::Path::new("../../models/onnx/silero/silero_vad.onnx");
        let wav = std::path::Path::new("../../data/replay/real_short/000_1622.wav");
        if !model.exists() || !wav.exists() {
            eprintln!("SKIPPED real_speech VAD test: run `make models` first \
                       (model or corpus missing)");
            return;
        }
        let pcm = crate::tts::read_wav_mono(wav, MODEL_SAMPLE_RATE).unwrap();
        let mut vad = SileroVad::new(model).unwrap();
        let mut ep = Endpointer::new(VadConfig::default());

        let mut max_prob = 0.0f32;
        let mut fired = false;
        for frame in pcm.chunks_exact(VAD_FRAME_SAMPLES) {
            let p = vad.frame_probability(frame).unwrap();
            max_prob = max_prob.max(p);
            if matches!(ep.push(p, true), Some(VadEvent::BargeIn)) {
                fired = true;
                break;
            }
        }
        assert!(max_prob > 0.9,
                "real speech must reach a confident probability, got {max_prob} \
                 — if this is ~0.0 the 64-sample context is being dropped again");
        assert!(fired, "barge-in must fire on real speech during playback");
    }

    #[test]
    fn reset_clears_state_but_not_config() {
        let cfg = VadConfig { hangover_ms: 512, ..Default::default() };
        let mut ep = Endpointer::new(cfg);
        feed(&mut ep, 0.9, 500, false);
        assert!(ep.in_speech());
        ep.reset();
        assert!(!ep.in_speech());
        assert_eq!(ep.config().hangover_ms, 512);
    }
}
