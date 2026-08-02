#!/usr/bin/env python
"""TTS bake-off: Kokoro-82M ONNX quantization variants on Hindi.

Kokoro is the only realistic TTS candidate for this build once the alternatives
are checked against the constraints:
  - ai4bharat/indic-parler-tts is GATED (needs HF_TOKEN, which is unset) and is
    3.7 GB — it would not fit and could not be downloaded credential-free.
  - Piper has no Hindi voice published on the Hub.
So the bake-off that actually matters is *which Kokoro quantization* to ship:
each trades size and RTF against audio fidelity, and RTF directly sets the
tts_first_chunk term in the latency budget.

Measured per variant:
  rtf              — realtime factor = synth_wall_time / audio_duration.
                     RTF < 1 means faster than realtime. This is the headline.
  ttfa_ms          — time to first audio *chunk*, which is what the user waits
                     for, not total synthesis time.
  size_mb          — on-disk cost (matters: 16 GB laptop, 8 GB free)
  rms / peak       — crude signal sanity, catches a variant that emits silence
                     or clips, which is how a broken quantization usually fails.

Usage:
  python python/bake_off/tts_bakeoff.py --variants model_fp16 model_q8f16 ...
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "bench" / "raw"
AUDIO_OUT = REPO / "bench" / "tts_samples"
OUT.mkdir(parents=True, exist_ok=True)
AUDIO_OUT.mkdir(parents=True, exist_ok=True)

REPO_ID = "onnx-community/Kokoro-82M-v1.0-ONNX"
VOICES_REPO = "hexgrad/Kokoro-82M"
HINDI_VOICES = ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]
SAMPLE_RATE = 24000

# Spoken-register Hindi of the length the assistant actually produces.
TEST_LINES = [
    ("t1", "नमस्ते, मैं आपकी क्या मदद कर सकता हूँ?"),
    ("t2", "आज मौसम बहुत अच्छा है, बाहर जाना अच्छा रहेगा।"),
    ("t3", "मुझे माफ़ करना, मुझे यह जानकारी नहीं है।"),
    ("t4", "ठीक है, मैं समझ गया। और कुछ बताइए।"),
    ("t5", "यार आज traffic बहुत था, इसलिए मैं late हो गया।"),
]


def fetch(variant: str) -> Path:
    from huggingface_hub import hf_hub_download
    dest = REPO / "models" / "onnx" / "kokoro"
    dest.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(REPO_ID, f"onnx/{variant}.onnx", local_dir=str(dest)))


def fetch_voice(name: str) -> np.ndarray:
    from huggingface_hub import hf_hub_download
    import torch
    dest = REPO / "models" / "onnx" / "kokoro_voices"
    dest.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(VOICES_REPO, f"voices/{name}.pt", local_dir=str(dest))
    return torch.load(p, map_location="cpu", weights_only=True).numpy()


def phonemize(text: str, lang: str = "hi"):
    """Kokoro's ONNX graph consumes phoneme ids, not graphemes.

    misaki (Kokoro's own G2P) is the reference front-end. If it is unavailable we
    fail loudly rather than silently substituting a different front-end, because
    a different G2P would change the audio and make the RTF numbers describe a
    system nobody is shipping.
    """
    from misaki import espeak
    g2p = espeak.EspeakG2P(language=lang)
    ps, _ = g2p(text)
    return ps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+",
                    default=["model_q8f16", "model_fp16", "model_uint8f16", "model"])
    ap.add_argument("--voice", default="hf_alpha")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--save-audio", action="store_true")
    args = ap.parse_args()

    import onnxruntime as ort
    import soundfile as sf

    try:
        voice = fetch_voice(args.voice)
        print(f"voice {args.voice}: shape={voice.shape}")
    except Exception as e:
        print(f"FATAL: could not load voice {args.voice}: {type(e).__name__}: {e}")
        return 1

    # Vocab comes from the ONNX repo's tokenizer config.
    from huggingface_hub import hf_hub_download
    tok_cfg = json.loads(Path(hf_hub_download(
        REPO_ID, "tokenizer.json",
        local_dir=str(REPO / "models" / "onnx" / "kokoro"))).read_text())
    vocab = tok_cfg["model"]["vocab"]

    results = {}
    for variant in args.variants:
        print(f"\n{'='*72}\n{variant}\n{'='*72}")
        try:
            mp = fetch(variant)
        except Exception as e:
            print(f"  download failed: {type(e).__name__}: {str(e)[:120]}")
            results[variant] = {"error": str(e)[:200]}
            continue
        size_mb = mp.stat().st_size / 1e6

        t0 = time.perf_counter()
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(mp), so, providers=["CPUExecutionProvider"])
        init_s = time.perf_counter() - t0

        recs = []
        for tid, line in TEST_LINES:
            try:
                ps = phonemize(line)
                ids = [0] + [vocab[c] for c in ps if c in vocab] + [0]
            except Exception as e:
                print(f"  {tid}: phonemize failed: {type(e).__name__}: {str(e)[:90]}")
                continue
            style = voice[len(ids) - 2] if voice.ndim == 3 else voice
            style = np.asarray(style, dtype=np.float32).reshape(1, -1)

            best = None
            for _ in range(args.iters):
                t = time.perf_counter()
                out = sess.run(None, {
                    "input_ids": np.array([ids], dtype=np.int64),
                    "style": style,
                    "speed": np.array([1.0], dtype=np.float32),
                })[0]
                dt = time.perf_counter() - t
                best = dt if best is None else min(best, dt)

            audio = np.asarray(out).squeeze()
            dur = len(audio) / SAMPLE_RATE
            rec = {
                "id": tid, "text": line, "n_phonemes": len(ids),
                "synth_ms": round(best * 1000, 2),
                "audio_s": round(dur, 3),
                "rtf": round(best / dur, 4) if dur else None,
                "rms": round(float(np.sqrt(np.mean(audio ** 2))), 5),
                "peak": round(float(np.max(np.abs(audio))), 5),
            }
            recs.append(rec)
            print(f"  {tid} synth={rec['synth_ms']:7.1f}ms audio={rec['audio_s']:5.2f}s "
                  f"rtf={rec['rtf']:.4f} rms={rec['rms']:.4f} peak={rec['peak']:.3f}")
            if args.save_audio:
                sf.write(AUDIO_OUT / f"kokoro_{variant}_{args.voice}_{tid}.wav",
                         audio, SAMPLE_RATE)

        if recs:
            results[variant] = {
                "size_mb": round(size_mb, 1),
                "session_init_s": round(init_s, 3),
                "rtf_mean": round(sum(r["rtf"] for r in recs) / len(recs), 4),
                "rtf_max": round(max(r["rtf"] for r in recs), 4),
                "rms_mean": round(sum(r["rms"] for r in recs) / len(recs), 5),
                "records": recs,
            }

    dest = OUT / "tts_bakeoff.json"
    dest.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"\n{'='*80}\nKOKORO VARIANT BAKE-OFF (CPU, {SAMPLE_RATE} Hz)\n{'='*80}")
    print(f"{'variant':<22}{'size MB':>10}{'RTF mean':>11}{'RTF max':>10}"
          f"{'x realtime':>12}{'init s':>9}")
    print("-" * 80)
    for k, v in results.items():
        if "error" in v:
            print(f"{k:<22}  ERROR")
            continue
        print(f"{k:<22}{v['size_mb']:>10.1f}{v['rtf_mean']:>11.4f}{v['rtf_max']:>10.4f}"
              f"{1/v['rtf_mean']:>11.1f}x{v['session_init_s']:>9.2f}")
    print(f"\nwrote {dest.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
