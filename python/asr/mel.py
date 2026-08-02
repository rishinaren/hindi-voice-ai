#!/usr/bin/env python
"""Log-Mel filterbank frontend for the IndicConformer CTC model.

The exported ONNX graph starts at `audio_signal: [batch, 80, time]` — the
feature extractor is **not** in the graph. So this frontend is ours to
implement, and it must match NeMo's `AudioToMelSpectrogramPreprocessor`
bit-for-bit-ish or the acoustic model sees out-of-distribution input and WER
collapses.

That makes it the natural target for the custom kernel in P6 (§6 lists "the
streaming log-Mel + normalization frontend for ASR" first among the candidates):
it is on the hot path of every single turn, it is ours rather than a cuBLAS call
we cannot beat, and it has an unambiguous reference implementation to test
numerics against.

NeMo's defaults for Conformer ASR, which this reproduces:
    sample_rate      16000
    window_size      0.025 s -> win_length 400
    window_stride    0.01 s  -> hop_length 160
    n_fft            512
    features         80
    window           hann (periodic)
    preemph          0.97
    dither           1e-5   (training only; disabled at inference for determinism)
    mag_power        2.0    (power spectrogram)
    log              ln(x + 2**-24)
    normalize        per_feature (per-utterance, per-mel-bin mean/std)
    mel filters      librosa slaney-normalised, fmin=0, fmax=sr/2
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
N_FFT = 512
WIN_LENGTH = 400          # 25 ms
HOP_LENGTH = 160          # 10 ms
N_MELS = 80
PREEMPH = 0.97
LOG_ZERO_GUARD = 2.0 ** -24


def _hz_to_mel_slaney(f: np.ndarray) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3
    mels = (f - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    hi = f >= min_log_hz
    mels[hi] = min_log_mel + np.log(f[hi] / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(m: np.ndarray) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3
    freqs = f_min + f_sp * m
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    hi = m >= min_log_mel
    freqs[hi] = min_log_hz * np.exp(logstep * (m[hi] - min_log_mel))
    return freqs


def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT,
                   n_mels: int = N_MELS) -> np.ndarray:
    """Slaney-normalised mel filterbank, shape [n_mels, n_fft//2 + 1].

    Reimplemented rather than imported from librosa so the Rust and CUDA ports
    have a single readable definition to match, and so the pipeline has one less
    heavyweight runtime dependency.
    """
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0, sr / 2.0, n_freqs)

    mel_min, mel_max = _hz_to_mel_slaney(np.array([0.0])), _hz_to_mel_slaney(
        np.array([sr / 2.0]))
    mel_pts = np.linspace(mel_min[0], mel_max[0], n_mels + 2)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts.reshape(-1, 1) - fftfreqs.reshape(1, -1)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney normalisation: unit *area* per filter, not unit peak.
    enorm = 2.0 / (hz_pts[2:n_mels + 2] - hz_pts[:n_mels])
    fb *= enorm[:, None]
    return fb.astype(np.float32)


_FB_CACHE: dict[tuple, np.ndarray] = {}


def get_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT,
                   n_mels: int = N_MELS) -> np.ndarray:
    key = (sr, n_fft, n_mels)
    if key not in _FB_CACHE:
        _FB_CACHE[key] = mel_filterbank(sr, n_fft, n_mels)
    return _FB_CACHE[key]


def log_mel(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    win_length: int = WIN_LENGTH,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
    preemph: float = PREEMPH,
    normalize: str = "per_feature",
    dither: float = 0.0,
) -> np.ndarray:
    """Return [n_mels, n_frames] float32 features, NeMo-compatible.

    `dither` defaults to 0.0 rather than NeMo's training value of 1e-5: adding
    noise at inference would make every benchmark run non-reproducible, which
    §8 forbids.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if dither > 0:
        x = x + dither * np.random.randn(*x.shape).astype(np.float32)

    # Pre-emphasis: y[n] = x[n] - a*x[n-1], first sample passed through.
    if preemph is not None:
        x = np.concatenate([x[:1], x[1:] - preemph * x[:-1]]).astype(np.float32)

    # Centered STFT with reflect padding — NeMo/librosa default.
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode="reflect")

    window = np.hanning(win_length + 1)[:-1].astype(np.float32)  # periodic
    if win_length < n_fft:  # centre the window inside the FFT frame
        lpad = (n_fft - win_length) // 2
        window = np.pad(window, (lpad, n_fft - win_length - lpad))

    n_frames = 1 + (len(xp) - n_fft) // hop_length
    if n_frames <= 0:
        return np.zeros((n_mels, 0), dtype=np.float32)

    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    frames = xp[idx] * window                       # [n_frames, n_fft]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)     # [n_frames, n_fft//2+1]
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # mag_power=2

    fb = get_filterbank(sr, n_fft, n_mels)          # [n_mels, n_freqs]
    mel = fb @ power.T                              # [n_mels, n_frames]
    logmel = np.log(mel + LOG_ZERO_GUARD)

    if normalize == "per_feature":
        # Per-utterance, per-mel-bin standardisation. NeMo uses an unbiased
        # (ddof=1) std here; using ddof=0 shifts features slightly and measurably
        # degrades WER on short utterances.
        mean = logmel.mean(axis=1, keepdims=True)
        std = logmel.std(axis=1, ddof=1, keepdims=True)
        logmel = (logmel - mean) / (std + 1e-5)
    elif normalize == "all_features":
        logmel = (logmel - logmel.mean()) / (logmel.std(ddof=1) + 1e-5)

    return logmel.astype(np.float32)


if __name__ == "__main__":
    fb = get_filterbank()
    print(f"filterbank: {fb.shape}, sum={fb.sum():.4f}, "
          f"nonzero rows={np.count_nonzero(fb.sum(1))}")
    rng = np.random.default_rng(0)
    a = rng.standard_normal(16000).astype(np.float32) * 0.1
    f = log_mel(a)
    print(f"log_mel(1.0 s): {f.shape}  mean={f.mean():.4f} std={f.std():.4f}")
