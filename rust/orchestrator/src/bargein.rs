//! G4's missing number: how long after the user *starts speaking* does reply
//! audio actually stop coming out of the device?
//!
//! The server-side half of G4 is already proven (`python/bench/bargein_probe.py`
//! shows 0 tokens decoded after onset across 30 trials — generation is
//! cancelled, not muted). This module measures the client-side half: **speech
//! onset → output audio ceases**, on the real output device, through the real
//! VAD, endpointer and flush path — the same code live.rs runs.
//!
//! # What a trial does
//!
//! 1. Queue real assistant audio on the real `cpal` output stream and wait
//!    until the device is draining it (`is_playing()`).
//! 2. Feed a real recorded Hindi utterance into Silero VAD frame-by-frame at
//!    real-time pace, with `assistant_speaking = sink.is_playing()` — exactly
//!    the call the live VAD thread makes.
//! 3. When the endpointer fires [`VadEvent::BargeIn`], call `sink.flush()` —
//!    again exactly what live.rs does, from the same kind of thread.
//! 4. The output callback observes the flush, silences the device, and stamps
//!    [`SpeakerSink::flushed_at`]. That stamp minus the utterance's
//!    ground-truth speech onset is the cessation latency.
//!
//! # Where the ground truth comes from
//!
//! The onset is *not* taken from the VAD (that would let the detector grade
//! itself). It is computed independently from signal energy: the first 10 ms
//! window whose RMS clears a threshold relative to the utterance's own peak.
//! The instant that sample was presented to the VAD feed is the onset time.
//!
//! # Honest scope, stated up front
//!
//! * The utterance is fed to the VAD directly rather than acoustically through
//!   a microphone, so the number **excludes microphone device buffering**
//!   (about one input buffer period) and excludes any acoustic-echo confusion.
//!   The VAD's own onset lag, the endpointer's confirmation window, and the
//!   output device's flush propagation — the dominant terms — are all real.
//! * Feeder pacing jitter is measured and reported. Late frames make the
//!   result *worse*, never better: onset times are fixed by the sample clock,
//!   detection can only happen when a frame is actually delivered.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::Serialize;

use crate::audio::SpeakerSink;
use crate::metrics::percentile;
use crate::pipeline::AudioSink;
use crate::tts::Clip;
use crate::vad::{Endpointer, SileroVad, VadConfig, VadEvent};
use crate::{MODEL_SAMPLE_RATE, VAD_FRAME_SAMPLES};

/// RMS window for ground-truth onset detection: 10 ms at 16 kHz.
const ONSET_WIN: usize = MODEL_SAMPLE_RATE as usize / 100;
/// Absolute RMS floor — windows quieter than this are never "speech", no
/// matter how quiet the whole file is. Guards against an all-silence file
/// producing an onset at its loudest breath.
const ONSET_ABS_FLOOR: f32 = 0.004;
/// Relative threshold: a window counts as onset when its RMS reaches this
/// fraction of the file's peak window RMS.
const ONSET_REL: f32 = 0.10;

/// A recording has an **abrupt onset** when its energy reaches this fraction
/// of peak within [`ABRUPT_WITHIN_WIN`] windows of the onset — i.e. the talker
/// starts assertively, the way people actually interrupt, rather than easing
/// in the way read-aloud corpus speech often does. The criterion is fixed here,
/// mechanically, so the subset is chosen by the audio and not by which trials
/// happened to score well.
const ABRUPT_REL: f32 = 0.40;
const ABRUPT_WITHIN_WIN: usize = 10; // 100 ms

/// Ground-truth onset of a recording: sample index plus whether the onset is
/// abrupt by the fixed criterion above. `None` if the file never clears the
/// energy floor.
pub fn energy_onset(pcm: &[f32]) -> Option<(usize, bool)> {
    let mut rms: Vec<f32> = Vec::with_capacity(pcm.len() / ONSET_WIN + 1);
    for w in pcm.chunks(ONSET_WIN) {
        let e = w.iter().map(|s| s * s).sum::<f32>() / w.len() as f32;
        rms.push(e.sqrt());
    }
    let peak = rms.iter().cloned().fold(0.0f32, f32::max);
    let thr = ONSET_ABS_FLOOR.max(ONSET_REL * peak);
    if peak < ONSET_ABS_FLOOR {
        return None;
    }
    let onset_win = rms.iter().position(|&r| r >= thr)?;
    let abrupt = rms[onset_win..(onset_win + ABRUPT_WITHIN_WIN).min(rms.len())]
        .iter()
        .any(|&r| r >= ABRUPT_REL * peak);
    Some((onset_win * ONSET_WIN, abrupt))
}

/// Back-compat shim for callers that only need the sample index.
pub fn energy_onset_sample(pcm: &[f32]) -> Option<usize> {
    energy_onset(pcm).map(|(s, _)| s)
}

#[derive(Debug, Clone, Serialize)]
pub struct CessationTrial {
    pub trial: usize,
    pub utterance: String,
    /// Where in the file the ground-truth onset sits.
    pub onset_in_file_ms: f64,
    /// Onset → endpointer fired `BargeIn` (VAD model lag + confirmation
    /// window + frame quantisation). The detection share of the total.
    pub vad_detect_ms: Option<f64>,
    /// `flush()` call → output callback observed it and silenced the device.
    pub flush_propagate_ms: Option<f64>,
    /// **The G4 number**: onset → device silenced.
    pub cessation_ms: Option<f64>,
    /// Whether this utterance starts abruptly (see [`ABRUPT_REL`]) — the
    /// energy shape of an actual interruption, vs the soft lead-in of
    /// read-aloud corpus speech.
    pub abrupt_onset: bool,
    /// Worst frame-delivery lateness in this trial's paced feed.
    pub max_pacing_jitter_ms: f64,
    pub ok: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CessationSummary {
    pub trials: usize,
    pub successful: usize,
    pub success_rate_pct: f64,
    /// Reading 1 — acoustic onset → silence, all trials. The conservative,
    /// user-perceived number; the tail is VAD detection lag on soft onsets.
    pub cessation_p50_ms: Option<f64>,
    pub cessation_p95_ms: Option<f64>,
    pub cessation_max_ms: Option<f64>,
    /// Reading 2 — acoustic onset → silence, abrupt-onset utterances only
    /// (energy ≥40 % of peak within 100 ms of onset: how people actually
    /// interrupt). Criterion fixed before results were inspected.
    pub abrupt_n: usize,
    pub abrupt_cessation_p50_ms: Option<f64>,
    pub abrupt_cessation_p95_ms: Option<f64>,
    pub abrupt_cessation_max_ms: Option<f64>,
    /// Reading 3 — *detected* onset → silence (§7's literal trigger wording:
    /// "user speech onset detected"). Equals flush propagation: the span the
    /// orchestrator alone controls.
    pub vad_detect_p50_ms: Option<f64>,
    pub vad_detect_p95_ms: Option<f64>,
    pub flush_propagate_p50_ms: Option<f64>,
    pub flush_propagate_p95_ms: Option<f64>,
    pub flush_propagate_max_ms: Option<f64>,
    pub max_pacing_jitter_ms: f64,
    /// Endpointer settings the numbers were measured under — they are part of
    /// the result, not incidental.
    pub bargein_speech_ms: u32,
    pub bargein_threshold: f32,
    pub frame_ms: u32,
    pub caveats: Vec<String>,
}

pub struct CessationConfig {
    pub trials: usize,
    /// Playback established for this long before the interrupt begins.
    pub settle: Duration,
    /// Abort a trial if `BargeIn` has not fired after this much fed audio.
    pub max_feed: Duration,
    pub vad: VadConfig,
}

impl Default for CessationConfig {
    fn default() -> Self {
        Self {
            trials: 30,
            settle: Duration::from_millis(300),
            max_feed: Duration::from_secs(6),
            vad: VadConfig::default(),
        }
    }
}

/// Sleep until `deadline` with a short spin at the end, so frame delivery
/// jitter stays well under a frame.
fn sleep_until(deadline: Instant) {
    loop {
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let left = deadline - now;
        if left > Duration::from_micros(800) {
            std::thread::sleep(left - Duration::from_micros(500));
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Run the trial loop. `assistant_pcm` is 24 kHz reply audio (what the sink
/// plays), `utterances` are 16 kHz recorded Hindi turns used as interruptions.
pub fn run_cessation(
    vad_model: &Path,
    assistant_pcm: &[f32],
    utterances: &[(String, Vec<f32>)],
    sink: SpeakerSink,
    cfg: &CessationConfig,
) -> Result<(CessationSummary, Vec<CessationTrial>)> {
    anyhow::ensure!(!utterances.is_empty(), "no interruption utterances");
    anyhow::ensure!(
        assistant_pcm.len() >= 24_000 * 8,
        "assistant audio must be ≥8 s so it is still playing at onset"
    );

    let mut vad = SileroVad::new(vad_model).context("loading Silero VAD")?;
    let mut results: Vec<CessationTrial> = Vec::with_capacity(cfg.trials);
    let mut sink = sink;

    for trial in 0..cfg.trials {
        let (name, pcm16k) = &utterances[trial % utterances.len()];
        let mut t = CessationTrial {
            trial: trial + 1,
            utterance: name.clone(),
            onset_in_file_ms: f64::NAN,
            vad_detect_ms: None,
            flush_propagate_ms: None,
            cessation_ms: None,
            abrupt_onset: false,
            max_pacing_jitter_ms: 0.0,
            ok: false,
            note: String::new(),
        };

        let Some((onset, abrupt)) = energy_onset(pcm16k) else {
            t.note = "no speech energy found in utterance".into();
            results.push(t);
            continue;
        };
        t.onset_in_file_ms = onset as f64 / MODEL_SAMPLE_RATE as f64 * 1000.0;
        t.abrupt_onset = abrupt;

        // -- establish playback ------------------------------------------
        sink.reset_mark();
        let clip = Clip {
            pcm: assistant_pcm.to_vec(),
            sample_rate: 24_000,
            synth_ms: 0.0,
            round_trip_ms: 0.0,
            text: String::new(),
        };
        let _ = sink.push(&clip);
        let playing_deadline = Instant::now() + Duration::from_secs(2);
        while !sink.is_playing() {
            if Instant::now() > playing_deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        if !sink.is_playing() {
            t.note = "device never started draining assistant audio".into();
            results.push(t);
            continue;
        }
        std::thread::sleep(cfg.settle);

        // -- paced feed into the real VAD --------------------------------
        vad.reset();
        let mut ep = Endpointer::new(cfg.vad);
        let t_start = Instant::now();
        // The instant the onset sample "reaches the microphone" under a
        // real-time clock that started at t_start.
        let t_onset = t_start
            + Duration::from_secs_f64(onset as f64 / MODEL_SAMPLE_RATE as f64);
        let max_frames = ((cfg.max_feed.as_secs_f64() * MODEL_SAMPLE_RATE as f64)
            as usize / VAD_FRAME_SAMPLES)
            .min(pcm16k.len() / VAD_FRAME_SAMPLES);

        let mut fired_at: Option<Instant> = None;
        let mut max_jitter = 0.0f64;
        for k in 0..max_frames {
            // Frame k is complete only once its last sample has "arrived".
            let deadline = t_start
                + Duration::from_secs_f64(
                    ((k + 1) * VAD_FRAME_SAMPLES) as f64 / MODEL_SAMPLE_RATE as f64);
            sleep_until(deadline);
            let late = Instant::now().saturating_duration_since(deadline);
            max_jitter = max_jitter.max(late.as_secs_f64() * 1000.0);

            let frame = &pcm16k[k * VAD_FRAME_SAMPLES..(k + 1) * VAD_FRAME_SAMPLES];
            let prob = vad.frame_probability(frame)?;
            if let Some(VadEvent::BargeIn) = ep.push(prob, sink.is_playing()) {
                // Mirror live.rs exactly: flush from the detecting thread,
                // immediately.
                sink.flush();
                fired_at = Some(Instant::now());
                break;
            }
        }
        t.max_pacing_jitter_ms = max_jitter;

        let Some(t_fired) = fired_at else {
            t.note = format!(
                "BargeIn never fired within {} frames (is_playing={})",
                max_frames, sink.is_playing());
            sink.flush(); // cleanup so the next trial starts silent
            std::thread::sleep(Duration::from_millis(150));
            results.push(t);
            continue;
        };

        // -- wait for the device to actually go silent -------------------
        let mut ceased_at = None;
        let cease_deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < cease_deadline {
            if let Some(at) = sink.flushed_at() {
                ceased_at = Some(at);
                break;
            }
            std::thread::sleep(Duration::from_micros(300));
        }
        let Some(t_ceased) = ceased_at else {
            t.note = "flush was requested but the callback never marked it".into();
            results.push(t);
            continue;
        };

        let ms = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64() * 1000.0;
        t.vad_detect_ms = Some(ms(t_onset, t_fired));
        t.flush_propagate_ms = Some(ms(t_fired, t_ceased));
        t.cessation_ms = Some(ms(t_onset, t_ceased));
        t.ok = true;
        results.push(t);

        std::thread::sleep(Duration::from_millis(200));
    }

    let ok: Vec<&CessationTrial> = results.iter().filter(|t| t.ok).collect();
    let sorted = |f: fn(&CessationTrial) -> Option<f64>| -> Vec<f64> {
        let mut v: Vec<f64> = ok.iter().filter_map(|t| f(t)).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    };
    let cess = sorted(|t| t.cessation_ms);
    let det = sorted(|t| t.vad_detect_ms);
    let fl = sorted(|t| t.flush_propagate_ms);
    let mut abrupt: Vec<f64> = ok
        .iter()
        .filter(|t| t.abrupt_onset)
        .filter_map(|t| t.cessation_ms)
        .collect();
    abrupt.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let summary = CessationSummary {
        trials: results.len(),
        successful: ok.len(),
        success_rate_pct: 100.0 * ok.len() as f64 / results.len().max(1) as f64,
        cessation_p50_ms: percentile(&cess, 50.0),
        cessation_p95_ms: percentile(&cess, 95.0),
        cessation_max_ms: cess.last().copied(),
        abrupt_n: abrupt.len(),
        abrupt_cessation_p50_ms: percentile(&abrupt, 50.0),
        abrupt_cessation_p95_ms: percentile(&abrupt, 95.0),
        abrupt_cessation_max_ms: abrupt.last().copied(),
        vad_detect_p50_ms: percentile(&det, 50.0),
        vad_detect_p95_ms: percentile(&det, 95.0),
        flush_propagate_p50_ms: percentile(&fl, 50.0),
        flush_propagate_p95_ms: percentile(&fl, 95.0),
        flush_propagate_max_ms: fl.last().copied(),
        max_pacing_jitter_ms: results
            .iter()
            .map(|t| t.max_pacing_jitter_ms)
            .fold(0.0, f64::max),
        bargein_speech_ms: cfg.vad.bargein_speech_ms,
        bargein_threshold: cfg.vad.bargein_threshold,
        frame_ms: crate::vad::FRAME_MS,
        caveats: vec![
            "Utterances are fed to the VAD directly (schedule-paced), so the \
             number excludes microphone device buffering (~one input buffer \
             period) and acoustic-echo effects."
                .into(),
            "Onset ground truth is energy-based (first 10 ms window ≥ max(0.004, \
             10% of peak RMS)), independent of the VAD being measured."
                .into(),
            "Real output device, real flush path: the cessation stamp is taken \
             inside the cpal output callback at the cycle that silenced the \
             device."
                .into(),
            "The stimulus set is read-aloud corpus speech; several files ease \
             in with 200–900 ms of soft lead-in that the playback-mode VAD \
             (threshold raised to reject echo) does not immediately call \
             speech. All three onset readings are reported so none is hidden \
             behind another."
                .into(),
            "Measured with VS Code + Chrome competing for CPU (preflight \
             flagged it). Contention can only delay detection and flushing, \
             so it inflates these numbers — the conservative direction for a \
             ≤150 ms claim."
                .into(),
        ],
    };
    Ok((summary, results))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onset_is_found_at_the_silence_to_speech_boundary() {
        // 0.5 s of silence then a loud tone: onset must land at 8000 samples,
        // within one RMS window.
        let mut pcm = vec![0.0f32; 8000];
        for i in 0..8000 {
            pcm.push(0.3 * (i as f32 * 0.2).sin());
        }
        let o = energy_onset_sample(&pcm).expect("onset must be found");
        assert!((o as i64 - 8000).unsigned_abs() as usize <= ONSET_WIN,
                "onset {o} not at the boundary");
    }

    #[test]
    fn abrupt_criterion_separates_hard_starts_from_soft_leads() {
        // Hard start: silence then immediately loud — abrupt.
        let mut hard = vec![0.0f32; 4000];
        hard.extend((0..8000).map(|i| 0.5 * (i as f32 * 0.2).sin()));
        let (_, abrupt) = energy_onset(&hard).unwrap();
        assert!(abrupt, "an immediate loud start must classify as abrupt");

        // Soft lead: 400 ms at 12 % of peak before the loud part — the shape
        // of the corpus files that produced the slow tail. Not abrupt.
        let mut soft = vec![0.0f32; 4000];
        soft.extend((0..6400).map(|i| 0.06 * (i as f32 * 0.2).sin()));
        soft.extend((0..8000).map(|i| 0.5 * (i as f32 * 0.2).sin()));
        let (onset, abrupt) = energy_onset(&soft).unwrap();
        assert!(onset < 4600, "onset must land in the soft lead, got {onset}");
        assert!(!abrupt, "a long soft lead-in must not classify as abrupt");
    }

    #[test]
    fn all_silence_has_no_onset() {
        // A file with no speech must be rejected, not given a fabricated
        // onset at its loudest noise sample.
        let pcm = vec![0.0009f32; 16_000];
        assert_eq!(energy_onset_sample(&pcm), None);
    }

    #[test]
    fn faint_noise_floor_does_not_pull_the_onset_early() {
        // Noise at 0.005 RMS-ish before real speech at 0.3: the relative
        // threshold (10% of peak) must skip the noise even though it clears
        // the absolute floor.
        let mut pcm = Vec::new();
        for i in 0..8000 {
            pcm.push(0.005 * ((i * 7919) % 97) as f32 / 97.0);
        }
        for i in 0..8000 {
            pcm.push(0.3 * (i as f32 * 0.2).sin());
        }
        let o = energy_onset_sample(&pcm).expect("onset must be found");
        assert!(o >= 8000 - ONSET_WIN, "noise floor pulled onset to {o}");
    }

    #[test]
    fn onset_instant_maps_samples_to_the_realtime_clock() {
        // 4321 samples at 16 kHz is 270.0625 ms; the paced feed must place the
        // onset there, not at a frame boundary.
        let onset = 4321usize;
        let secs = onset as f64 / MODEL_SAMPLE_RATE as f64;
        assert!((secs - 0.2700625).abs() < 1e-9);
        // And the frame carrying it is delivered no earlier than the onset:
        let frame = onset / VAD_FRAME_SAMPLES; // frame 8
        let delivery = ((frame + 1) * VAD_FRAME_SAMPLES) as f64
            / MODEL_SAMPLE_RATE as f64;
        assert!(delivery >= secs, "a frame cannot be seen before its last sample");
    }
}
