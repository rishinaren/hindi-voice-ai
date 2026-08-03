//! The measurement contract from §7 of the build brief, in code.
//!
//! Every latency number this project reports comes from here. The definitions
//! are deliberately written out in full because the whole value of the project
//! rests on them being defensible.
//!
//! # `voice_to_voice_ms`
//!
//! * **Start** — the instant the VAD emits its end-of-speech event.
//! * **Stop**  — the instant the first audio sample of the reply is handed to
//!   the output device.
//!
//! "Handed to the output device" means the sample was written into the buffer
//! that the `cpal` output callback is draining, i.e. the last point this
//! process controls. Everything after that (device buffering, and on this
//! machine possibly a Bluetooth radio hop) is outside the process and is
//! reported separately rather than hidden.
//!
//! # Why `end_of_speech_inclusive_ms` also exists
//!
//! A VAD does not fire the moment a talker stops; it waits out a hangover
//! window to be sure the pause is not just a breath. The user perceives silence
//! for `hangover + voice_to_voice`. Reporting only `voice_to_voice_ms` would be
//! the flattering half of the truth, so both are always recorded and both are
//! always reported. §7: *"Never report only the flattering one."*
//!
//! # Clock
//!
//! [`std::time::Instant`] — monotonic, unaffected by NTP steps or wall-clock
//! adjustment. Wall-clock time appears only as a human-readable session label.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Which end of the pipeline produced a turn, so mixed runs stay separable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// GPU path: vLLM + LoRA + 4-bit + custom kernel.
    GpuVllm,
    /// CPU path: llama.cpp Q4_K_M, no GPU, offline-capable.
    CpuLlamaCpp,
    /// Honest baseline: HF transformers fp16, non-streaming end to end.
    BaselineHfFp16,
}

/// How the input audio reached the orchestrator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSource {
    /// A human actually spoke into a microphone.
    LiveMic,
    /// A pre-recorded utterance replayed for repeatability (§7 requires both).
    ReplayedWav,
}

/// Stage timestamps for one conversational turn.
///
/// Each field is an [`Instant`] captured at the moment the named event
/// happened. Nothing is derived until [`TurnTimer::finish`], so a dropped or
/// out-of-order stage is visible as `None` rather than silently folded into a
/// neighbouring stage.
#[derive(Debug, Clone)]
pub struct TurnTimer {
    pub turn_index: u32,
    pub mode: Mode,
    pub input_source: InputSource,

    /// t0. VAD declared end-of-speech. This is the start of `voice_to_voice_ms`.
    pub vad_endpoint: Instant,
    /// How long the VAD waited in silence before declaring the endpoint.
    pub hangover: Duration,
    /// When the talker actually stopped producing speech energy, i.e.
    /// `vad_endpoint - hangover`. Start of `end_of_speech_inclusive_ms`.
    pub speech_offset: Instant,

    /// Final (non-partial) ASR transcript available.
    pub asr_final: Option<Instant>,
    /// First token received from the LLM.
    pub llm_first_token: Option<Instant>,
    /// First PCM chunk produced by TTS.
    pub tts_first_chunk: Option<Instant>,
    /// First reply sample handed to the output device. This is the stop mark.
    pub audio_out: Option<Instant>,

    pub asr_text: String,
    pub llm_text: String,
    /// Set when the turn was cut short by barge-in; the turn is then excluded
    /// from latency percentiles and counted in the barge-in stats instead.
    pub barged_in: bool,
}

impl TurnTimer {
    pub fn start(
        turn_index: u32,
        mode: Mode,
        input_source: InputSource,
        hangover: Duration,
    ) -> Self {
        Self::start_at(turn_index, mode, input_source, hangover, Instant::now())
    }

    /// Start a turn whose endpoint happened at a known earlier instant.
    ///
    /// The live path needs this. The VAD runs on its own thread and reports the
    /// endpoint over a channel, so by the time the pipeline sees it, some
    /// milliseconds of channel delivery and scheduling have already elapsed.
    /// Calling `Instant::now()` here would silently subtract that delay from
    /// every measurement — reporting a latency the system never achieved. So t0
    /// is captured where the event actually occurred and carried across.
    pub fn start_at(
        turn_index: u32,
        mode: Mode,
        input_source: InputSource,
        hangover: Duration,
        endpoint_at: Instant,
    ) -> Self {
        let now = endpoint_at;
        Self {
            turn_index,
            mode,
            input_source,
            vad_endpoint: now,
            hangover,
            speech_offset: now.checked_sub(hangover).unwrap_or(now),
            asr_final: None,
            llm_first_token: None,
            tts_first_chunk: None,
            audio_out: None,
            asr_text: String::new(),
            llm_text: String::new(),
            barged_in: false,
        }
    }

    pub fn mark_asr_final(&mut self, text: impl Into<String>) {
        self.asr_final.get_or_insert_with(Instant::now);
        self.asr_text = text.into();
    }
    pub fn mark_llm_first_token(&mut self) {
        self.llm_first_token.get_or_insert_with(Instant::now);
    }
    pub fn mark_tts_first_chunk(&mut self) {
        self.tts_first_chunk.get_or_insert_with(Instant::now);
    }
    pub fn mark_audio_out(&mut self) {
        self.audio_out.get_or_insert_with(Instant::now);
    }

    // --- explicit-instant variants -----------------------------------------
    //
    // A stage that happens inside a concurrent task cannot call the `now()`
    // variants above, because the timer is not shared across tasks — the task
    // captures an `Instant` and the timer is updated after the join. Calling
    // `Instant::now()` at that point would stamp every stage with the *join*
    // time, collapsing the breakdown to zeros. That bug shipped once here and
    // produced `stage_tts_ms = 0.0` on a run where TTS demonstrably took
    // hundreds of milliseconds, so these variants exist to make the correct
    // thing the easy thing.

    pub fn mark_llm_first_token_at(&mut self, t: Instant) {
        self.llm_first_token.get_or_insert(t);
    }
    pub fn mark_tts_first_chunk_at(&mut self, t: Instant) {
        self.tts_first_chunk.get_or_insert(t);
    }
    pub fn mark_audio_out_at(&mut self, t: Instant) {
        self.audio_out.get_or_insert(t);
    }

    /// Collapse the instants into a serialisable record of millisecond spans.
    pub fn finish(self) -> TurnRecord {
        let ms = |a: Instant, b: Instant| (b.duration_since(a)).as_secs_f64() * 1000.0;
        let from_endpoint = |t: Option<Instant>| t.map(|t| ms(self.vad_endpoint, t));

        let v2v = from_endpoint(self.audio_out);
        TurnRecord {
            turn_index: self.turn_index,
            mode: self.mode,
            input_source: self.input_source,
            wall_clock_unix_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),

            voice_to_voice_ms: v2v,
            // The honest, human-perceived number: hangover is real silence the
            // user sat through.
            end_of_speech_inclusive_ms: v2v
                .map(|v| v + self.hangover.as_secs_f64() * 1000.0),
            vad_hangover_ms: self.hangover.as_secs_f64() * 1000.0,

            asr_final_ms: from_endpoint(self.asr_final),
            llm_first_token_ms: from_endpoint(self.llm_first_token),
            tts_first_chunk_ms: from_endpoint(self.tts_first_chunk),
            audio_out_ms: v2v,

            // Per-stage durations, so a regression can be attributed to a stage
            // rather than just observed in the total.
            stage_asr_ms: self.asr_final.map(|t| ms(self.vad_endpoint, t)),
            stage_llm_ms: match (self.asr_final, self.llm_first_token) {
                (Some(a), Some(l)) => Some(ms(a, l)),
                _ => None,
            },
            stage_tts_ms: match (self.llm_first_token, self.tts_first_chunk) {
                (Some(l), Some(t)) => Some(ms(l, t)),
                _ => None,
            },
            stage_playout_ms: match (self.tts_first_chunk, self.audio_out) {
                (Some(t), Some(a)) => Some(ms(t, a)),
                _ => None,
            },

            asr_text: self.asr_text,
            llm_text: self.llm_text,
            barged_in: self.barged_in,
            complete: v2v.is_some(),
        }
    }
}

/// One JSONL line. This is the artifact §7 and §8 require; every latency claim
/// in `RESULTS.md` traces back to a file full of these.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRecord {
    pub turn_index: u32,
    pub mode: Mode,
    pub input_source: InputSource,
    pub wall_clock_unix_ms: u64,

    pub voice_to_voice_ms: Option<f64>,
    pub end_of_speech_inclusive_ms: Option<f64>,
    pub vad_hangover_ms: f64,

    pub asr_final_ms: Option<f64>,
    pub llm_first_token_ms: Option<f64>,
    pub tts_first_chunk_ms: Option<f64>,
    pub audio_out_ms: Option<f64>,

    pub stage_asr_ms: Option<f64>,
    pub stage_llm_ms: Option<f64>,
    pub stage_tts_ms: Option<f64>,
    pub stage_playout_ms: Option<f64>,

    pub asr_text: String,
    pub llm_text: String,
    pub barged_in: bool,
    /// False when a stage never fired, e.g. the turn was cancelled. Incomplete
    /// turns must never enter a latency percentile.
    pub complete: bool,
}

/// Append-only JSONL sink. Flushes every record: a crash mid-run must not cost
/// the measurements already taken.
pub struct MetricsWriter {
    path: PathBuf,
    file: std::io::BufWriter<std::fs::File>,
    count: u32,
}

impl MetricsWriter {
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating {}", dir.display()))?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        Ok(Self { path, file: std::io::BufWriter::new(file), count: 0 })
    }

    pub fn write(&mut self, rec: &TurnRecord) -> Result<()> {
        use std::io::Write;
        serde_json::to_writer(&mut self.file, rec)?;
        self.file.write_all(b"\n")?;
        self.file.flush()?;
        self.count += 1;
        Ok(())
    }

    pub fn path(&self) -> &Path { &self.path }
    pub fn count(&self) -> u32 { self.count }
}

/// Percentile of an already-sorted slice, using nearest-rank.
///
/// Nearest-rank (rather than linear interpolation) is chosen so a reported p95
/// is always a value that was actually measured, not one synthesised between
/// two samples.
pub fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = (p / 100.0 * sorted.len() as f64).ceil().max(1.0) as usize;
    sorted.get(rank.min(sorted.len()) - 1).copied()
}

/// Summary over completed, non-barged-in turns.
#[derive(Debug, Clone, Serialize)]
pub struct LatencySummary {
    pub n: usize,
    pub n_excluded_incomplete: usize,
    pub n_excluded_bargein: usize,
    pub p50: Option<f64>,
    pub p90: Option<f64>,
    pub p95: Option<f64>,
    pub p99: Option<f64>,
    pub mean: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean_stage_asr_ms: Option<f64>,
    pub mean_stage_llm_ms: Option<f64>,
    pub mean_stage_tts_ms: Option<f64>,
    pub mean_stage_playout_ms: Option<f64>,
    pub p50_end_of_speech_inclusive: Option<f64>,
}

fn mean_of(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

pub fn summarize(records: &[TurnRecord]) -> LatencySummary {
    let n_bargein = records.iter().filter(|r| r.barged_in).count();
    let usable: Vec<&TurnRecord> =
        records.iter().filter(|r| r.complete && !r.barged_in).collect();
    let n_incomplete = records.len() - usable.len() - n_bargein;

    let mut v2v: Vec<f64> = usable.iter().filter_map(|r| r.voice_to_voice_ms).collect();
    v2v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut incl: Vec<f64> =
        usable.iter().filter_map(|r| r.end_of_speech_inclusive_ms).collect();
    incl.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let collect = |f: fn(&TurnRecord) -> Option<f64>| -> Vec<f64> {
        usable.iter().filter_map(|r| f(r)).collect()
    };

    LatencySummary {
        n: v2v.len(),
        n_excluded_incomplete: n_incomplete,
        n_excluded_bargein: n_bargein,
        p50: percentile(&v2v, 50.0),
        p90: percentile(&v2v, 90.0),
        p95: percentile(&v2v, 95.0),
        p99: percentile(&v2v, 99.0),
        mean: mean_of(&v2v),
        min: v2v.first().copied(),
        max: v2v.last().copied(),
        mean_stage_asr_ms: mean_of(&collect(|r| r.stage_asr_ms)),
        mean_stage_llm_ms: mean_of(&collect(|r| r.stage_llm_ms)),
        mean_stage_tts_ms: mean_of(&collect(|r| r.stage_tts_ms)),
        mean_stage_playout_ms: mean_of(&collect(|r| r.stage_playout_ms)),
        p50_end_of_speech_inclusive: percentile(&incl, 50.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(v2v: Option<f64>, barged: bool) -> TurnRecord {
        TurnRecord {
            turn_index: 0,
            mode: Mode::CpuLlamaCpp,
            input_source: InputSource::ReplayedWav,
            wall_clock_unix_ms: 0,
            voice_to_voice_ms: v2v,
            end_of_speech_inclusive_ms: v2v.map(|v| v + 200.0),
            vad_hangover_ms: 200.0,
            asr_final_ms: None,
            llm_first_token_ms: None,
            tts_first_chunk_ms: None,
            audio_out_ms: v2v,
            stage_asr_ms: None,
            stage_llm_ms: None,
            stage_tts_ms: None,
            stage_playout_ms: None,
            asr_text: String::new(),
            llm_text: String::new(),
            barged_in: barged,
            complete: v2v.is_some(),
        }
    }

    #[test]
    fn percentile_is_nearest_rank_and_never_interpolates() {
        let v = [10.0, 20.0, 30.0, 40.0];
        // Every returned value must be one of the input samples.
        for p in [1.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 100.0] {
            let got = percentile(&v, p).unwrap();
            assert!(v.contains(&got), "p{p} returned {got}, not a measured sample");
        }
        assert_eq!(percentile(&v, 50.0), Some(20.0));
        assert_eq!(percentile(&v, 100.0), Some(40.0));
        assert_eq!(percentile(&[], 50.0), None);
    }

    #[test]
    fn incomplete_and_barged_in_turns_are_excluded_from_percentiles() {
        let records = vec![
            rec(Some(100.0), false),
            rec(Some(200.0), false),
            rec(None, false),        // never produced audio
            rec(Some(999.0), true),  // barge-in: not a latency sample
        ];
        let s = summarize(&records);
        assert_eq!(s.n, 2, "only the two clean turns count");
        assert_eq!(s.n_excluded_incomplete, 1);
        assert_eq!(s.n_excluded_bargein, 1);
        assert_eq!(s.p50, Some(100.0));
        assert_eq!(s.max, Some(200.0), "the 999ms barged turn must not set max");
    }

    #[test]
    fn inclusive_metric_is_always_larger_by_exactly_the_hangover() {
        let mut t = TurnTimer::start(0, Mode::CpuLlamaCpp, InputSource::LiveMic,
                                     Duration::from_millis(250));
        t.mark_audio_out();
        let r = t.finish();
        let v = r.voice_to_voice_ms.unwrap();
        let i = r.end_of_speech_inclusive_ms.unwrap();
        assert!((i - v - 250.0).abs() < 1e-6, "inclusive must add exactly the hangover");
        assert!(i > v, "the honest number is never smaller than the flattering one");
    }

    #[test]
    fn explicit_instants_preserve_the_stage_breakdown() {
        // Regression guard for a bug that shipped: marks captured inside a
        // concurrent task were re-stamped with Instant::now() after the join,
        // so stage_tts_ms and stage_playout_ms both read 0.0 on a run where TTS
        // demonstrably took hundreds of ms. The `_at` variants must keep the
        // real spacing.
        let t0 = Instant::now();
        let mut t = TurnTimer::start(0, Mode::CpuLlamaCpp, InputSource::ReplayedWav,
                                     Duration::from_millis(320));
        t.vad_endpoint = t0;
        t.asr_final = Some(t0 + Duration::from_millis(100));
        t.mark_llm_first_token_at(t0 + Duration::from_millis(400));
        t.mark_tts_first_chunk_at(t0 + Duration::from_millis(700));
        t.mark_audio_out_at(t0 + Duration::from_millis(710));

        let r = t.finish();
        assert!((r.stage_asr_ms.unwrap() - 100.0).abs() < 1.0);
        assert!((r.stage_llm_ms.unwrap() - 300.0).abs() < 1.0);
        assert!((r.stage_tts_ms.unwrap() - 300.0).abs() < 1.0,
                "TTS stage must not collapse to zero");
        assert!((r.stage_playout_ms.unwrap() - 10.0).abs() < 1.0);
        assert!((r.voice_to_voice_ms.unwrap() - 710.0).abs() < 1.0);
    }

    #[test]
    fn stage_marks_are_monotonic_and_idempotent() {
        let mut t = TurnTimer::start(1, Mode::GpuVllm, InputSource::LiveMic,
                                     Duration::from_millis(100));
        t.mark_asr_final("नमस्ते");
        let first = t.asr_final;
        t.mark_asr_final("something else");
        assert_eq!(t.asr_final, first, "re-marking must not move the timestamp");
        assert_eq!(t.asr_text, "something else", "but text still updates");

        t.mark_llm_first_token();
        t.mark_tts_first_chunk();
        t.mark_audio_out();
        let r = t.finish();
        let (a, l, tt, o) = (
            r.asr_final_ms.unwrap(), r.llm_first_token_ms.unwrap(),
            r.tts_first_chunk_ms.unwrap(), r.audio_out_ms.unwrap(),
        );
        assert!(a <= l && l <= tt && tt <= o, "stages must be ordered: {a} {l} {tt} {o}");
        assert!(r.complete);
    }
}
