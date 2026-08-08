#!/usr/bin/env python
"""Audit the voice capture before anything is trained or cloned on it.

# Why this is a gate and not a report

A cloning model reproduces the recording, not the speaker. Room reverb, a
codec's low-pass, a noisy floor and a clipped peak all become permanent
properties of "your voice" as far as the model is concerned, and none of them
are removable downstream. Every latency and similarity number measured
afterwards is then measuring the capture.

So this runs *first*, on the GPU box, before a single model is downloaded, and
exits non-zero on a hard failure. A rental that aborts here costs a few minutes.
A rental that discovers the same problem after the bake-off costs the bake-off.

# What it checks

Eight of the nine checks are plain signal processing and cost milliseconds:
format, clipping, level, DC offset, noise floor and SNR, a reverb proxy, a
codec-bandwidth cliff, and utterance segmentation. The ninth — speaker-embedding
consistency across blocks — is the only one with a model in it, and it is also
the one that produces a number needed later: the **same-speaker cosine ceiling**
against which any synthesized-vs-real similarity score has to be read. A raw
cosine with no ceiling and no floor is uninterpretable.

# The codec cliff is the non-obvious one

A Bluetooth headset or a re-encoded m4a will happily report 48 kHz in its
container while carrying nothing above 8 kHz. The container is not evidence.
Natural speech rolls off gently; a codec low-pass is a cliff, so the detector
compares energy just below and just above the usual cutoff rather than trusting
the declared sample rate.

# On the thresholds

The thresholds below are policy, not measurement — engineering judgement about
what is recoverable, written down so they can be argued with. The *measured*
values are all in the emitted JSON regardless of which side of a threshold they
land on.

Usage:
  python python/voice/capture_audit.py --dir data/voice/raw
  python python/voice/capture_audit.py --file take.wav --quick   # no model
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]

# ---- policy thresholds -----------------------------------------------------
SR_FAIL_BELOW = 22_050        # below this there is no detail to clone
SR_WARN_BELOW = 44_100
CLIP_FAIL_FRAC = 1e-3         # 0.1 % of samples pinned = audible and permanent
CLIP_WARN_FRAC = 1e-4
PEAK_WARN_HOT_DB = -1.0
PEAK_WARN_QUIET_DB = -30.0
SNR_FAIL_DB = 20.0
SNR_WARN_DB = 35.0
RT60_WARN_S = 0.40            # a normal soft-furnished room
RT60_FAIL_S = 0.70            # bathroom / bare hallway territory
CLIFF_WARN_DB = 18.0          # gentle natural rolloff vs a codec low-pass
CLIFF_FAIL_DB = 28.0
DC_WARN = 0.01
XSPK_WARN_COS = 0.75          # a block that drifts from the session centroid

VAD_REL_DB = 25.0             # speech frames sit within this of the peak frame
FRAME_MS, HOP_MS = 25.0, 10.0


# ---- io --------------------------------------------------------------------
def load_mono(path: Path):
    """Return (mono float32 in [-1,1], sr, meta). Keeps per-channel stats.

    A stereo file with one dead channel is a real and common interface fault;
    naively downmixing would halve the level and hide it, so channel RMS is
    reported before the downmix rather than after.
    """
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    info = sf.info(str(path))
    per_ch = [float(np.sqrt(np.mean(x[:, c] ** 2))) for c in range(x.shape[1])]
    mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    meta = {
        "channels": int(x.shape[1]),
        "subtype": info.subtype,
        "format": info.format,
        "channel_rms": per_ch,
        "duration_s": round(len(mono) / sr, 3),
    }
    return mono.astype(np.float32), int(sr), meta


def db(x: float) -> float:
    return -np.inf if x <= 0 else 20.0 * math.log10(x)


def frame_rms_db(x: np.ndarray, sr: int):
    win = max(1, int(sr * FRAME_MS / 1000))
    hop = max(1, int(sr * HOP_MS / 1000))
    if len(x) < win:
        return np.array([db(float(np.sqrt(np.mean(x**2))))]) if len(x) else np.array([])
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-20)
    return 20.0 * np.log10(rms)


# ---- checks ----------------------------------------------------------------
def analyse_levels(x: np.ndarray) -> dict:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    clipped = int(np.sum(np.abs(x) >= 0.999))
    return {
        "peak_dbfs": round(db(peak), 2),
        "rms_dbfs": round(db(float(np.sqrt(np.mean(x**2)))), 2),
        "clipped_samples": clipped,
        "clipped_frac": round(clipped / max(1, len(x)), 8),
        "dc_offset": round(float(np.mean(x)), 6),
    }


def analyse_noise(fdb: np.ndarray) -> dict:
    """Noise floor from the quiet tail of the frame-energy distribution.

    The 10th percentile of frame energy is the room between words; the 90th is
    speech. Their difference is the working SNR — a more honest figure than one
    measured against a hand-picked "silent" region, which flatters the take by
    letting you choose the quietest moment in it.
    """
    if fdb.size == 0:
        return {"noise_floor_dbfs": None, "speech_dbfs": None, "snr_db": None}
    noise = float(np.percentile(fdb, 10))
    speech = float(np.percentile(fdb, 90))
    return {
        "noise_floor_dbfs": round(noise, 2),
        "speech_dbfs": round(speech, 2),
        "snr_db": round(speech - noise, 2),
    }


def analyse_bandwidth(x: np.ndarray, sr: int) -> dict:
    """Detect a codec/Bluetooth low-pass, which the container will not reveal.

    Compares mean spectral energy in a band below the usual 8 kHz cutoff with
    one above it. Real speech decays smoothly across that boundary; an encoder
    leaves a cliff.
    """
    nyq = sr / 2
    if nyq < 10_000:
        return {"cliff_db": None, "note": f"sr {sr} too low to test for a cliff"}
    n = min(len(x), sr * 30)  # 30 s is plenty and keeps the FFT cheap
    if n < sr:
        return {"cliff_db": None, "note": "clip too short"}
    seg = x[:n] * np.hanning(n)
    mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(n, 1 / sr)

    def band_db(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return db(float(np.sqrt(np.mean(mag[m] ** 2)))) if m.any() else -np.inf

    below, above = band_db(6_500, 7_500), band_db(8_500, 9_500)
    cliff = below - above
    return {
        "band_6k5_7k5_db": round(below, 2),
        "band_8k5_9k5_db": round(above, 2),
        "cliff_db": round(float(cliff), 2) if np.isfinite(cliff) else None,
    }


def estimate_rt60(x: np.ndarray, sr: int, fdb: np.ndarray) -> dict:
    """Reverb proxy via Schroeder decay on speech offsets.

    Honest about what this is: Schroeder backward integration is defined for a
    measured impulse response, and speech offsets are not impulses. Applied
    blind it is directional, not precise — good enough to separate a closet from
    a kitchen, not good enough to quote as a room's RT60. Reported as a proxy
    and named accordingly.
    """
    if fdb.size < 50:
        return {"rt60_proxy_s": None, "n_decays": 0}
    hop = max(1, int(sr * HOP_MS / 1000))
    speech_lvl = float(np.percentile(fdb, 90))
    thresh = speech_lvl - 10.0
    active = fdb > thresh

    slopes = []
    for i in range(20, len(active) - 40):
        # an offset: 200 ms of speech, then it stops
        if active[i] and not active[i + 1] and active[i - 20:i].all():
            tail = x[(i + 1) * hop:(i + 41) * hop]        # 400 ms after
            if len(tail) < hop * 20:
                continue
            e = tail.astype(np.float64) ** 2
            sch = np.cumsum(e[::-1])[::-1]                 # backward integration
            if sch[0] <= 0:
                continue
            curve = 10.0 * np.log10(sch / sch[0] + 1e-20)
            m = (curve <= -5.0) & (curve >= -25.0)
            if m.sum() < 10:
                continue
            t = np.arange(len(curve))[m] / sr
            slope = np.polyfit(t, curve[m], 1)[0]          # dB per second
            if slope < -1.0:
                slopes.append(-60.0 / slope)
    if not slopes:
        return {"rt60_proxy_s": None, "n_decays": 0}
    return {"rt60_proxy_s": round(float(np.median(slopes)), 3),
            "n_decays": len(slopes)}


def segment_utterances(x: np.ndarray, sr: int, fdb: np.ndarray):
    """Energy VAD -> utterance spans, so the one-second gaps can be verified."""
    if fdb.size == 0:
        return []
    hop = max(1, int(sr * HOP_MS / 1000))
    thresh = float(np.percentile(fdb, 90)) - VAD_REL_DB
    active = fdb > thresh
    spans, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            if (i - start) * HOP_MS >= 300:               # ignore clicks
                spans.append((start * hop, i * hop))
            start = None
    if start is not None:
        spans.append((start * hop, len(x)))
    return spans


# ---- the one check with a model in it --------------------------------------
def speaker_embeddings(segments, sr: int, device: str):
    """x-vectors per utterance via WavLM-base-plus-sv.

    Chosen over SpeechBrain's ECAPA purely to avoid adding a dependency tree to
    a rented box: this loads through the `transformers` already pinned for the
    serving path, and is MIT licensed. Expects 16 kHz.
    """
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    name = "microsoft/wavlm-base-plus-sv"
    fe = AutoFeatureExtractor.from_pretrained(name)
    model = WavLMForXVector.from_pretrained(name).to(device).eval()

    embs = []
    with torch.no_grad():
        for seg in segments:
            if len(seg) < sr // 2:                        # <0.5 s is not a voice
                continue
            if sr != 16_000:
                import soxr
                seg = soxr.resample(seg, sr, 16_000)
            inp = fe(seg, sampling_rate=16_000, return_tensors="pt")
            e = model(**{k: v.to(device) for k, v in inp.items()}).embeddings
            embs.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy()[0])
    return np.array(embs) if embs else np.zeros((0, 512))


def cosine_stats(embs: np.ndarray) -> dict:
    if len(embs) < 2:
        return {"n": int(len(embs)), "mean_pairwise_cos": None}
    sim = embs @ embs.T
    iu = np.triu_indices(len(embs), k=1)
    v = sim[iu]
    return {
        "n": int(len(embs)),
        "mean_pairwise_cos": round(float(v.mean()), 4),
        "p05_pairwise_cos": round(float(np.percentile(v, 5)), 4),
        "min_pairwise_cos": round(float(v.min()), 4),
    }


# ---- verdicts --------------------------------------------------------------
def judge(r: dict) -> list[tuple[str, str, str]]:
    """-> [(level, check, message)] with level in {FAIL, WARN, OK}."""
    v: list[tuple[str, str, str]] = []

    sr = r["sample_rate"]
    if sr < SR_FAIL_BELOW:
        v.append(("FAIL", "sample_rate", f"{sr} Hz — below {SR_FAIL_BELOW}, no detail to clone"))
    elif sr < SR_WARN_BELOW:
        v.append(("WARN", "sample_rate", f"{sr} Hz — usable, {SR_WARN_BELOW} preferred"))
    else:
        v.append(("OK", "sample_rate", f"{sr} Hz"))

    ch = r["channels"]
    if ch > 1:
        rms = r["channel_rms"]
        if min(rms) < max(rms) * 0.05:
            v.append(("FAIL", "channels", f"{ch}ch with a near-dead channel {rms} — check the interface"))
        else:
            v.append(("WARN", "channels", f"{ch}ch — downmixed to mono; record mono next time"))
    else:
        v.append(("OK", "channels", "mono"))

    cf = r["clipped_frac"]
    if cf > CLIP_FAIL_FRAC:
        v.append(("FAIL", "clipping", f"{r['clipped_samples']} samples ({cf:.2%}) pinned — unrecoverable"))
    elif cf > CLIP_WARN_FRAC:
        v.append(("WARN", "clipping", f"{r['clipped_samples']} samples ({cf:.3%}) pinned"))
    else:
        v.append(("OK", "clipping", "none"))

    pk = r["peak_dbfs"]
    if pk > PEAK_WARN_HOT_DB:
        v.append(("WARN", "level", f"peak {pk} dBFS — hot, aim for -6"))
    elif pk < PEAK_WARN_QUIET_DB:
        v.append(("WARN", "level", f"peak {pk} dBFS — quiet, the floor will dominate"))
    else:
        v.append(("OK", "level", f"peak {pk} dBFS"))

    snr = r.get("snr_db")
    if snr is None:
        v.append(("WARN", "snr", "not measurable"))
    elif snr < SNR_FAIL_DB:
        v.append(("FAIL", "snr", f"{snr} dB — the floor is in every generated sample"))
    elif snr < SNR_WARN_DB:
        v.append(("WARN", "snr", f"{snr} dB — usable, {SNR_WARN_DB}+ preferred"))
    else:
        v.append(("OK", "snr", f"{snr} dB"))

    rt = r.get("rt60_proxy_s")
    if rt is None:
        v.append(("WARN", "reverb", f"no clean decays found ({r.get('n_decays', 0)})"))
    elif rt > RT60_FAIL_S:
        v.append(("FAIL", "reverb", f"~{rt}s proxy — the room is in the clone permanently"))
    elif rt > RT60_WARN_S:
        v.append(("WARN", "reverb", f"~{rt}s proxy — try a softer room"))
    else:
        v.append(("OK", "reverb", f"~{rt}s proxy"))

    cl = r.get("cliff_db")
    if cl is None:
        v.append(("WARN", "bandwidth", r.get("bandwidth_note", "not testable")))
    elif cl > CLIFF_FAIL_DB:
        v.append(("FAIL", "bandwidth", f"{cl} dB cliff at 8 kHz — band-limited source (Bluetooth or re-encode)"))
    elif cl > CLIFF_WARN_DB:
        v.append(("WARN", "bandwidth", f"{cl} dB cliff at 8 kHz — possible codec low-pass"))
    else:
        v.append(("OK", "bandwidth", f"{cl} dB across 8 kHz, natural rolloff"))

    if abs(r.get("dc_offset", 0.0)) > DC_WARN:
        v.append(("WARN", "dc_offset", f"{r['dc_offset']} — interface fault"))

    return v


# ---- driver ----------------------------------------------------------------
def audit_file(path: Path) -> dict:
    x, sr, meta = load_mono(path)
    fdb = frame_rms_db(x, sr)
    r: dict = {"file": path.name, "sample_rate": sr, **meta}
    r.update(analyse_levels(x))
    r.update(analyse_noise(fdb))
    bw = analyse_bandwidth(x, sr)
    r["bandwidth_note"] = bw.pop("note", None)
    r.update(bw)
    r.update(estimate_rt60(x, sr, fdb))
    spans = segment_utterances(x, sr, fdb)
    r["n_utterances"] = len(spans)
    r["speech_s"] = round(sum((b - a) for a, b in spans) / sr, 2)
    r["_spans"] = spans
    r["_x"] = x
    r["checks"] = [{"level": l, "check": c, "detail": d} for l, c, d in judge(r)]
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO / "data" / "voice" / "raw"))
    ap.add_argument("--file")
    ap.add_argument("--out", default=str(REPO / "bench" / "raw" / "capture_audit.json"))
    ap.add_argument("--quick", action="store_true",
                    help="skip the speaker-embedding pass (no model, no GPU)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.file:
        files = [Path(args.file)]
    else:
        d = Path(args.dir)
        files = sorted(p for p in d.glob("*") if p.suffix.lower()
                       in {".wav", ".flac", ".m4a", ".mp3", ".aiff", ".aif"})
    if not files:
        print(f"no audio found in {args.dir}", file=sys.stderr)
        return 2

    print("── capture audit ───────────────────────────────────────────")
    results = []
    for f in files:
        r = audit_file(f)
        results.append(r)
        print(f"\n  {r['file']}  {r['duration_s']}s  "
              f"{r['n_utterances']} utterances / {r['speech_s']}s speech")
        for c in r["checks"]:
            mark = {"OK": "  ok ", "WARN": " warn", "FAIL": " FAIL"}[c["level"]]
            print(f"   {mark}  {c['check']:<12} {c['detail']}")

    session: dict = {}
    if not args.quick:
        import torch
        dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n── speaker consistency ({dev}) ─────────────────────────────")
        per_block, all_embs = {}, []
        for r in results:
            segs = [r["_x"][a:b] for a, b in r["_spans"]]
            e = speaker_embeddings(segs, r["sample_rate"], dev)
            if len(e):
                per_block[r["file"]] = e
                all_embs.append(e)
                st = cosine_stats(e)
                r["speaker"] = st
                print(f"  {r['file']:<28} n={st['n']:<4} "
                      f"within-block cos {st['mean_pairwise_cos']}")
        if all_embs:
            stacked = np.vstack(all_embs)
            centroid = stacked.mean(0)
            centroid /= np.linalg.norm(centroid)
            drift = {f: round(float(e.mean(0) @ centroid /
                                    np.linalg.norm(e.mean(0))), 4)
                     for f, e in per_block.items()}
            session = {
                "same_speaker_ceiling_cos": cosine_stats(stacked)["mean_pairwise_cos"],
                "block_centroid_cos": drift,
                "n_embeddings": int(len(stacked)),
                "model": "microsoft/wavlm-base-plus-sv",
            }
            print(f"\n  same-speaker ceiling (all blocks): "
                  f"{session['same_speaker_ceiling_cos']}")
            print("  ^ this is the number any synthesized-vs-real cosine "
                  "must be read against")
            for f, c in drift.items():
                if c < XSPK_WARN_COS:
                    print(f"   warn  {f} drifts from the session centroid "
                          f"(cos {c}) — mic or room changed mid-session?")

    for r in results:
        r.pop("_x", None)
        r.pop("_spans", None)

    fails = [(r["file"], c) for r in results for c in r["checks"]
             if c["level"] == "FAIL"]
    warns = sum(1 for r in results for c in r["checks"] if c["level"] == "WARN")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"files": results, "session": session,
         "n_fail": len(fails), "n_warn": warns}, indent=2))
    print(f"\n  wrote {out}")

    if fails:
        print(f"\nABORT: {len(fails)} hard failure(s) in the capture.", file=sys.stderr)
        for f, c in fails:
            print(f"  {f}: {c['check']} — {c['detail']}", file=sys.stderr)
        print("Re-record before spending GPU time on this.", file=sys.stderr)
        return 4
    print(f"\n  capture usable ({warns} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
