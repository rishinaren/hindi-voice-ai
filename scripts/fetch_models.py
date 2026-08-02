#!/usr/bin/env python
"""Fetch every model the offline stack needs. No credentials required.

All four are permissively licensed and **non-gated** — that is a deliberate
constraint, not luck. The AI4Bharat IndicConformer originals are gated and would
need `HF_TOKEN`; a non-gated MIT ONNX mirror is used instead so the whole build
runs from a clean clone with no credentials at all. See `LICENSES.md`.

Total: ~1.9 GB.

Usage:  python scripts/fetch_models.py [--skip-eval]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MODELS = [
    # (repo_id, filename or None for snapshot, local_dir, label, approx MB)
    ("istupakov/silero-vad-onnx", "silero_vad.onnx",
     "models/onnx/silero", "Silero VAD v5 (MIT)", 2),
    ("OpenVoiceOS/ai4bharat-indicconformer-hi-onnx", None,
     "models/onnx/indicconformer_hi", "IndicConformer Hindi ASR (MIT)", 620),
    ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf",
     "models/gguf", "Qwen3.5-2B Q4_K_M (Apache-2.0)", 1280),
]

# Kokoro is fetched lazily by the TTS service on first start, but pre-fetching
# keeps `make demo` from stalling for 25 s the first time.
KOKORO = [
    ("onnx-community/Kokoro-82M-v1.0-ONNX", "onnx/model_uint8f16.onnx",
     "models/onnx/kokoro", "Kokoro TTS uint8f16 (Apache-2.0)", 114),
    ("onnx-community/Kokoro-82M-v1.0-ONNX", "tokenizer.json",
     "models/onnx/kokoro", "Kokoro tokenizer", 1),
]
KOKORO_VOICES = ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-eval", action="store_true",
                    help="skip the 158 MB FLEURS Hindi eval set")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download, snapshot_download

    total = 0
    for repo, fname, dest, label, mb in MODELS + KOKORO:
        d = REPO / dest
        d.mkdir(parents=True, exist_ok=True)
        print(f"→ {label}  (~{mb} MB)")
        if fname is None:
            snapshot_download(repo, local_dir=str(d), max_workers=4)
        else:
            hf_hub_download(repo, fname, local_dir=str(d))
        total += mb

    print(f"→ Kokoro Hindi voices ({len(KOKORO_VOICES)})")
    for v in KOKORO_VOICES:
        hf_hub_download("hexgrad/Kokoro-82M", f"voices/{v}.pt",
                        local_dir=str(REPO / "models" / "onnx" / "kokoro_voices"))

    if not args.skip_eval:
        man = REPO / "data" / "fleurs_hi" / "dev_manifest.tsv"
        if man.exists():
            print("→ FLEURS Hindi eval set: already present")
        else:
            print("→ FLEURS Hindi dev set (CC-BY-4.0, ~158 MB)")
            import subprocess, sys
            subprocess.run([sys.executable, str(REPO / "scripts" / "fetch_fleurs_hi.py")],
                           check=False)

    def du(p: Path) -> float:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6

    print("\n── on disk ─────────────────────────────────────────────")
    for sub in ["models/onnx/silero", "models/onnx/indicconformer_hi",
                "models/onnx/kokoro", "models/onnx/kokoro_voices", "models/gguf"]:
        p = REPO / sub
        if p.exists():
            print(f"  {du(p):9.1f} MB  {sub}")
    print(f"  {du(REPO/'models'):9.1f} MB  models/ total")

    manifest = {
        "models": [{"repo": r, "file": f, "dest": d, "label": lb}
                   for r, f, d, lb, _ in MODELS + KOKORO],
        "kokoro_voices": KOKORO_VOICES,
        "note": "All non-gated and permissively licensed; no HF_TOKEN required. "
                "Licences verified from each repo rather than from Hub metadata "
                "— see LICENSES.md.",
    }
    (REPO / "models" / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n  wrote models/MANIFEST.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
