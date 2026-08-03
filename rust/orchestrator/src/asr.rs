//! Hindi ASR: log-Mel frontend + IndicConformer CTC, in-process.
//!
//! Deliberately implemented in Rust rather than called out to a Python sidecar.
//! ASR sits directly between the VAD endpoint and the LLM request, so every
//! millisecond here lands in `voice_to_voice_ms`; an IPC hop plus a second
//! serialisation of the audio would be pure added latency on the metric the
//! project is judged on.
//!
//! # The frontend is ours to build
//!
//! The exported ONNX graph begins at `audio_signal: [batch, 80, time]` — the
//! feature extractor is not in the graph. This is a faithful port of
//! `python/asr/mel.py`, which was itself validated against librosa
//! (filterbank max abs error 1.9e-9). `tests` below re-checks the Rust output
//! against golden values so the two implementations cannot silently diverge.
//!
//! # Why CTC matters beyond accuracy
//!
//! A CTC head produces a per-frame distribution with no autoregressive
//! dependency, so a partial transcript costs only a re-decode of frames already
//! computed. That is what makes streaming partials nearly free and is why the
//! P1 bake-off chose this model over an encoder-decoder Whisper.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};

use crate::MODEL_SAMPLE_RATE;

pub const N_FFT: usize = 512;
pub const WIN_LENGTH: usize = 400;   // 25 ms
pub const HOP_LENGTH: usize = 160;   // 10 ms
pub const N_MELS: usize = 80;
const PREEMPH: f32 = 0.97;
/// NeMo's `log_zero_guard_value`: 2^-24.
const LOG_ZERO_GUARD: f32 = 5.9604645e-8;

fn hz_to_mel_slaney(f: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    let min_log_mel = MIN_LOG_HZ / F_SP;
    let logstep = (6.4f32).ln() / 27.0;
    if f >= MIN_LOG_HZ { min_log_mel + (f / MIN_LOG_HZ).ln() / logstep } else { f / F_SP }
}

fn mel_to_hz_slaney(m: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    let min_log_mel = MIN_LOG_HZ / F_SP;
    let logstep = (6.4f32).ln() / 27.0;
    if m >= min_log_mel { MIN_LOG_HZ * (logstep * (m - min_log_mel)).exp() } else { F_SP * m }
}

/// Slaney-normalised mel filterbank, `[N_MELS][N_FFT/2 + 1]`.
pub fn mel_filterbank(sr: u32, n_fft: usize, n_mels: usize) -> Vec<Vec<f32>> {
    let n_freqs = n_fft / 2 + 1;
    let fftfreqs: Vec<f32> = (0..n_freqs)
        .map(|i| i as f32 * (sr as f32 / 2.0) / (n_freqs - 1) as f32)
        .collect();

    let mel_max = hz_to_mel_slaney(sr as f32 / 2.0);
    let hz_pts: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_to_hz_slaney(mel_max * i as f32 / (n_mels + 1) as f32))
        .collect();

    let mut fb = vec![vec![0.0f32; n_freqs]; n_mels];
    for i in 0..n_mels {
        let (lo, ctr, hi) = (hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]);
        let (d0, d1) = (ctr - lo, hi - ctr);
        // Slaney normalisation is unit *area*, not unit peak.
        let enorm = 2.0 / (hi - lo);
        for (j, &f) in fftfreqs.iter().enumerate() {
            let lower = (f - lo) / d0;
            let upper = (hi - f) / d1;
            let v = lower.min(upper).max(0.0);
            fb[i][j] = v * enorm;
        }
    }
    fb
}

/// Reusable log-Mel extractor. Buffers are allocated once and reused across
/// turns — this runs inside the latency budget, so per-call allocation is a
/// cost we simply do not pay.
pub struct MelFrontend {
    filterbank: Vec<Vec<f32>>,
    window: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
}

impl MelFrontend {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);

        // Periodic Hann (hanning(N+1)[:-1]), zero-padded to N_FFT and centred —
        // matching librosa/NeMo. A symmetric window here shifts every frame's
        // energy slightly and quietly degrades WER.
        let mut window = vec![0.0f32; N_FFT];
        let lpad = (N_FFT - WIN_LENGTH) / 2;
        for i in 0..WIN_LENGTH {
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32
                                 / (WIN_LENGTH + 1 - 1) as f32).cos();
            window[lpad + i] = w;
        }

        Self {
            filterbank: mel_filterbank(MODEL_SAMPLE_RATE, N_FFT, N_MELS),
            window,
            fft,
            scratch: vec![Complex32::new(0.0, 0.0); N_FFT],
        }
    }

    /// Compute `[N_MELS][n_frames]` features, per-feature normalised.
    pub fn compute(&mut self, audio: &[f32]) -> Vec<Vec<f32>> {
        // Pre-emphasis: y[n] = x[n] - a*x[n-1].
        let mut x = Vec::with_capacity(audio.len());
        if !audio.is_empty() {
            x.push(audio[0]);
            for i in 1..audio.len() {
                x.push(audio[i] - PREEMPH * audio[i - 1]);
            }
        }

        // Centred STFT with reflect padding.
        let pad = N_FFT / 2;
        let mut xp = Vec::with_capacity(x.len() + 2 * pad);
        for i in 0..pad {
            xp.push(*x.get(pad - i).unwrap_or(&0.0));
        }
        xp.extend_from_slice(&x);
        for i in 0..pad {
            let idx = x.len().saturating_sub(2 + i);
            xp.push(*x.get(idx).unwrap_or(&0.0));
        }

        if xp.len() < N_FFT {
            return vec![Vec::new(); N_MELS];
        }
        let n_frames = 1 + (xp.len() - N_FFT) / HOP_LENGTH;
        let n_freqs = N_FFT / 2 + 1;
        let mut mel = vec![vec![0.0f32; n_frames]; N_MELS];

        let mut power = vec![0.0f32; n_freqs];
        for t in 0..n_frames {
            let off = t * HOP_LENGTH;
            for i in 0..N_FFT {
                self.scratch[i] = Complex32::new(xp[off + i] * self.window[i], 0.0);
            }
            self.fft.process(&mut self.scratch);
            for j in 0..n_freqs {
                let c = self.scratch[j];
                power[j] = c.re * c.re + c.im * c.im;   // mag_power = 2
            }
            for m in 0..N_MELS {
                let row = &self.filterbank[m];
                let mut acc = 0.0f32;
                for j in 0..n_freqs {
                    acc += row[j] * power[j];
                }
                mel[m][t] = (acc + LOG_ZERO_GUARD).ln();
            }
        }

        // per_feature normalisation: per-mel-bin mean/std across time, unbiased
        // (ddof=1) as NeMo does. ddof=0 measurably degrades WER on short
        // utterances, which is most of a conversation.
        for m in 0..N_MELS {
            let row = &mut mel[m];
            let n = row.len();
            if n < 2 { continue; }
            let mean = row.iter().sum::<f32>() / n as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>()
                / (n - 1) as f32;
            let std = var.sqrt();
            for v in row.iter_mut() {
                *v = (*v - mean) / (std + 1e-5);
            }
        }
        mel
    }
}

impl Default for MelFrontend {
    fn default() -> Self { Self::new() }
}

fn ort_err(ctx: &'static str) -> impl FnOnce(ort::Error) -> anyhow::Error {
    move |e| anyhow::anyhow!("{ctx}: {e}")
}

/// IndicConformer Hindi CTC over ONNX Runtime.
pub struct IndicConformer {
    session: ort::session::Session,
    tokens: Vec<String>,
    blank_id: usize,
    frontend: MelFrontend,
}

impl IndicConformer {
    pub fn new(model_path: impl AsRef<Path>, vocab_path: impl AsRef<Path>,
               threads: usize) -> Result<Self> {
        use ort::session::builder::GraphOptimizationLevel;

        let mut builder = ort::session::Session::builder()
            .map_err(ort_err("creating ORT session builder"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("optimization level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?;
        let session = builder
            .commit_from_file(model_path.as_ref())
            .map_err(ort_err("loading ASR model"))?;

        let (tokens, blank_id) = load_vocab(vocab_path.as_ref())?;
        Ok(Self { session, tokens, blank_id, frontend: MelFrontend::new() })
    }

    pub fn blank_id(&self) -> usize { self.blank_id }
    pub fn vocab_len(&self) -> usize { self.tokens.len() }

    /// Full transcribe: features -> encoder -> greedy CTC collapse.
    pub fn transcribe(&mut self, audio: &[f32]) -> Result<String> {
        let feats = self.frontend.compute(audio);
        let n_frames = feats.first().map(|r| r.len()).unwrap_or(0);
        if n_frames == 0 {
            return Ok(String::new());
        }

        // ONNX wants [1, N_MELS, T] contiguous.
        let mut flat = Vec::with_capacity(N_MELS * n_frames);
        for row in &feats {
            flat.extend_from_slice(row);
        }

        let input = ort::value::Tensor::from_array(
            (vec![1_i64, N_MELS as i64, n_frames as i64], flat))
            .map_err(ort_err("building audio_signal tensor"))?;
        let length = ort::value::Tensor::from_array((vec![1_i64], vec![n_frames as i64]))
            .map_err(ort_err("building length tensor"))?;

        // `run` borrows the session mutably and `outputs` borrows from it, so
        // the token ids must be collapsed out of the borrowed buffer *before*
        // touching `&self.tokens` again. Copying blank_id first and scoping the
        // outputs keeps the borrow checker satisfied without cloning logprobs.
        let blank_id = self.blank_id;
        let ids = {
            let outputs = self.session
                .run(ort::inputs!["audio_signal" => input, "length" => length])
                .map_err(ort_err("running ASR encoder"))?;
            let (shape, logprobs) = outputs["logprobs"]
                .try_extract_tensor::<f32>()
                .map_err(ort_err("extracting logprobs"))?;
            let n_classes = *shape.last().context("logprobs has no trailing dim")? as usize;
            anyhow::ensure!(n_classes > 0, "logprobs trailing dim is zero");
            ctc_collapse(logprobs, n_classes, blank_id)
        };
        Ok(detokenize(&self.tokens, &ids))
    }

    /// Standard CTC collapse: argmax per frame, drop repeats, drop blanks.
    pub fn greedy_decode(&self, logprobs: &[f32], n_classes: usize) -> String {
        let ids = ctc_collapse(logprobs, n_classes, self.blank_id);
        detokenize(&self.tokens, &ids)
    }
}

/// CTC greedy collapse: argmax per frame, drop adjacent repeats, drop blanks.
///
/// A free function rather than a method so it is testable without constructing
/// an ONNX session — the decode logic is where the off-by-one bugs live, and
/// requiring a 482 MB model to unit-test it would mean it never got tested.
pub fn ctc_collapse(logprobs: &[f32], n_classes: usize, blank_id: usize) -> Vec<usize> {
    let mut ids = Vec::new();
    let mut prev = usize::MAX;
    for frame in logprobs.chunks_exact(n_classes) {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in frame.iter().enumerate() {
            if v > best_v { best_v = v; best = i; }
        }
        if best != prev && best != blank_id {
            ids.push(best);
        }
        prev = best;
    }
    ids
}

/// SentencePiece detokenisation: U+2581 marks a word boundary.
pub fn detokenize(tokens: &[String], ids: &[usize]) -> String {
    let mut s = String::new();
    for &i in ids {
        if let Some(t) = tokens.get(i) {
            s.push_str(t);
        }
    }
    s.replace('\u{2581}', " ").trim().to_string()
}

/// Parse `vocab.txt` ("<token> <id>" per line). Returns (tokens, blank_id).
pub fn load_vocab(path: &Path) -> Result<(Vec<String>, usize)> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading vocab {}", path.display()))?;
    let mut map: HashMap<usize, String> = HashMap::new();
    for line in text.lines() {
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() { continue; }
        // rsplit: the token itself may legitimately contain a space.
        let Some((tok, idx)) = line.rsplit_once(' ') else { continue };
        if let Ok(i) = idx.trim().parse::<usize>() {
            map.insert(i, tok.to_string());
        }
    }
    anyhow::ensure!(!map.is_empty(), "vocab {} parsed to zero entries", path.display());
    let n = map.keys().max().copied().unwrap_or(0) + 1;
    let tokens: Vec<String> = (0..n).map(|i| map.get(&i).cloned().unwrap_or_default()).collect();

    // The blank is the last entry ("<blk>") in this export. Detect it rather
    // than hardcoding: a wrong blank id turns every transcript into noise, and
    // it fails silently — the model still runs and still emits plausible text.
    let blank_id = tokens.iter().position(|t| t == "<blk>" || t == "<blank>")
        .unwrap_or(n - 1);
    Ok((tokens, blank_id))
}

// ---------------------------------------------------------------------------
// Worker thread: the machinery behind speculative (streaming) ASR
// ---------------------------------------------------------------------------
//
// The whole streaming-ASR win rests on one observation about §7's clock:
// `voice_to_voice_ms` starts when the VAD *emits its end-of-speech event*,
// which is a full hangover window (default 320 ms) after the talker actually
// went quiet. Work done inside that window is work the metric never sees —
// legitimately, because the user is not waiting yet.
//
// So the endpointer announces the first silent frame (`SilenceCandidate`),
// the VAD thread submits the audio collected so far to this worker, and the
// encode runs *during* the hangover. When `SpeechEnd` confirms the turn, the
// transcript is typically already done: ASR-after-endpoint drops from ~200 ms
// to ~the cost of a channel hop. If the talker resumes instead, the job is
// dropped and the worker discards it.
//
// The worker is a dedicated OS thread rather than a tokio task for the same
// reason the VAD is: a 200 ms CPU-bound encode on the async runtime would
// starve the event loop that has to notice barge-ins.

/// A pending transcription. Await it with [`AsrJob::wait`].
pub struct AsrJob {
    rx: tokio::sync::oneshot::Receiver<std::result::Result<String, String>>,
}

impl AsrJob {
    /// Resolve to the transcript. Fails if the job was superseded by a newer
    /// submission (the caller should fall back to a fresh encode).
    pub async fn wait(self) -> Result<String> {
        match self.rx.await {
            Ok(Ok(t)) => Ok(t),
            Ok(Err(e)) => anyhow::bail!("ASR worker: {e}"),
            Err(_) => anyhow::bail!("ASR job superseded before completion"),
        }
    }
}

struct WorkItem {
    audio: Vec<f32>,
    /// Speculative jobs may be silently replaced by any newer submission —
    /// a newer snapshot always supersedes an older one of the same stream.
    preemptible: bool,
    reply: tokio::sync::oneshot::Sender<std::result::Result<String, String>>,
}

/// Cloneable, `Send` handle for submitting audio to the worker. Both the VAD
/// thread (speculative submits) and the pipeline (authoritative submits) hold
/// one, so a single model instance serves both and memory is not doubled.
#[derive(Clone)]
pub struct AsrHandle {
    tx: std::sync::mpsc::Sender<WorkItem>,
}

impl AsrHandle {
    /// Queue an encode. `preemptible` marks speculative submissions that a
    /// newer snapshot may replace.
    pub fn submit(&self, audio: Vec<f32>, preemptible: bool) -> AsrJob {
        let (reply, rx) = tokio::sync::oneshot::channel();
        // If the worker thread is gone the reply sender is dropped and the
        // job resolves to an error at `wait()` — no panic on this side.
        let _ = self.tx.send(WorkItem { audio, preemptible, reply });
        AsrJob { rx }
    }
}

/// Owns the worker thread. Keep it alive for as long as transcription is
/// needed; dropping it stops the thread once queued work drains.
pub struct AsrWorker {
    handle: AsrHandle,
    _thread: std::thread::JoinHandle<()>,
}

impl AsrWorker {
    /// Load the model on a dedicated thread and start serving jobs. Blocks
    /// until the model has actually loaded so a bad path fails here, loudly,
    /// rather than on the first turn.
    pub fn spawn(model_path: impl AsRef<Path>, vocab_path: impl AsRef<Path>,
                 threads: usize) -> Result<Self> {
        let model = model_path.as_ref().to_path_buf();
        let vocab = vocab_path.as_ref().to_path_buf();
        let (tx, rx) = std::sync::mpsc::channel::<WorkItem>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();

        let thread = std::thread::Builder::new()
            .name("asr-worker".into())
            .spawn(move || {
                let mut asr = match IndicConformer::new(&model, &vocab, threads) {
                    Ok(a) => {
                        let _ = ready_tx.send(Ok(()));
                        a
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(mut item) = rx.recv() {
                    // Coalesce: a newer submission supersedes an older
                    // *preemptible* one (its receiver sees "superseded").
                    // Non-preemptible jobs are processed in order.
                    while let Ok(newer) = rx.try_recv() {
                        if item.preemptible {
                            item = newer;
                        } else {
                            let res = asr.transcribe(&item.audio)
                                .map_err(|e| format!("{e:#}"));
                            let _ = item.reply.send(res);
                            item = newer;
                        }
                    }
                    let res = asr.transcribe(&item.audio)
                        .map_err(|e| format!("{e:#}"));
                    let _ = item.reply.send(res);
                }
            })
            .expect("spawn asr worker thread");

        ready_rx
            .recv()
            .context("ASR worker thread died before reporting readiness")??;
        Ok(Self { handle: AsrHandle { tx }, _thread: thread })
    }

    pub fn handle(&self) -> AsrHandle {
        self.handle.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filterbank_shape_and_normalisation() {
        let fb = mel_filterbank(16_000, N_FFT, N_MELS);
        assert_eq!(fb.len(), N_MELS);
        assert_eq!(fb[0].len(), N_FFT / 2 + 1);
        // Every filter must carry energy; an all-zero row means the mel spacing
        // collapsed and that bin is dead.
        for (i, row) in fb.iter().enumerate() {
            assert!(row.iter().sum::<f32>() > 0.0, "filter {i} is empty");
            assert!(row.iter().all(|v| *v >= 0.0), "filter {i} has negative gain");
        }
    }

    #[test]
    fn filterbank_total_matches_the_python_reference() {
        // python/asr/mel.py prints sum=2.5583 for this configuration, and that
        // implementation was verified against librosa to 1.9e-9. Pinning the
        // total here means the Rust and Python frontends cannot drift apart
        // without a test failing.
        let fb = mel_filterbank(16_000, N_FFT, N_MELS);
        let total: f32 = fb.iter().flat_map(|r| r.iter()).sum();
        assert!((total - 2.5583).abs() < 2e-3, "filterbank total {total}, want 2.5583");
    }

    #[test]
    fn mel_output_shape_follows_the_hop_length() {
        let mut fe = MelFrontend::new();
        let audio = vec![0.01f32; 16_000];       // 1.0 s
        let mel = fe.compute(&audio);
        assert_eq!(mel.len(), N_MELS);
        // Centred STFT over 1 s at hop 160 gives 101 frames, same as
        // python/asr/mel.py reports.
        assert_eq!(mel[0].len(), 101, "expected 101 frames for 1 s of audio");
    }

    #[test]
    fn per_feature_normalisation_zero_means_each_bin() {
        let mut fe = MelFrontend::new();
        let audio: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 0.01).sin() * 0.3)
            .collect();
        let mel = fe.compute(&audio);
        for (m, row) in mel.iter().enumerate() {
            let mean = row.iter().sum::<f32>() / row.len() as f32;
            assert!(mean.abs() < 1e-3, "bin {m} mean {mean} is not ~0 after normalisation");
        }
    }

    #[test]
    fn empty_and_tiny_inputs_do_not_panic() {
        let mut fe = MelFrontend::new();
        for n in [0usize, 1, 16, 399, 512] {
            let _ = fe.compute(&vec![0.0f32; n]);
        }
    }

    #[test]
    fn frontend_is_deterministic() {
        // Dither is disabled at inference; identical input must give identical
        // features or every benchmark becomes irreproducible.
        let mut a = MelFrontend::new();
        let mut b = MelFrontend::new();
        let audio: Vec<f32> = (0..8000).map(|i| ((i % 97) as f32 / 97.0) - 0.5).collect();
        assert_eq!(a.compute(&audio), b.compute(&audio));
    }

    /// Build fake logprobs whose per-frame argmax is exactly `seq`.
    fn logprobs_for(seq: &[usize], n_classes: usize) -> Vec<f32> {
        let mut lp = Vec::with_capacity(seq.len() * n_classes);
        for &s in seq {
            for c in 0..n_classes {
                lp.push(if c == s { 1.0 } else { 0.0 });
            }
        }
        lp
    }

    #[test]
    fn ctc_collapse_drops_blanks_and_adjacent_repeats() {
        // [1,1,blank,1,2,2] -> adjacent repeats collapse, blanks vanish, but the
        // blank between the two 1s *preserves* the second one. Getting this
        // wrong yields "क" instead of "कक" and is the classic CTC bug.
        let ids = ctc_collapse(&logprobs_for(&[1, 1, 3, 1, 2, 2], 4), 4, 3);
        assert_eq!(ids, vec![1, 1, 2]);
    }

    #[test]
    fn ctc_collapse_without_a_separating_blank_merges_repeats() {
        let ids = ctc_collapse(&logprobs_for(&[1, 1, 1, 2], 4), 4, 3);
        assert_eq!(ids, vec![1, 2], "adjacent repeats with no blank must merge");
    }

    #[test]
    fn ctc_collapse_on_all_blank_input_is_empty() {
        let ids = ctc_collapse(&logprobs_for(&[3, 3, 3, 3], 4), 4, 3);
        assert!(ids.is_empty(), "silence must transcribe to nothing, got {ids:?}");
    }

    #[test]
    fn detokenize_maps_sentencepiece_word_marks_to_spaces() {
        let tokens: Vec<String> =
            vec!["\u{2581}नम".into(), "स्ते".into(), "\u{2581}दुनिया".into()];
        assert_eq!(detokenize(&tokens, &[0, 1, 2]), "नमस्ते दुनिया");
    }

    #[test]
    fn detokenize_ignores_out_of_range_ids() {
        let tokens: Vec<String> = vec!["\u{2581}क".into()];
        assert_eq!(detokenize(&tokens, &[0, 999]), "क");
    }

    #[test]
    fn vocab_loader_finds_the_blank_and_indexes_by_id() {
        use std::io::Write;
        let dir = std::env::temp_dir().join("hv_asr_vocab_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("vocab.txt");
        let mut f = std::fs::File::create(&p).unwrap();
        // Deliberately out of order, to prove the loader indexes by the id
        // column rather than by line number.
        writeln!(f, "\u{2581}क 1").unwrap();
        writeln!(f, "<unk> 0").unwrap();
        writeln!(f, "<blk> 3").unwrap();
        writeln!(f, "ा 2").unwrap();
        drop(f);

        let (tokens, blank) = load_vocab(&p).unwrap();
        assert_eq!(tokens.len(), 4);
        assert_eq!(tokens[0], "<unk>");
        assert_eq!(tokens[1], "\u{2581}क");
        assert_eq!(blank, 3, "blank must be located by name, not assumed");
        std::fs::remove_dir_all(&dir).ok();
    }
}
