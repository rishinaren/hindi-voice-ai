#!/usr/bin/env python
"""Inspect specific HF repos: license, file list, on-disk size, gating.

Discovery told us what exists; this tells us what it would actually cost to
download and whether the format is usable from Rust (ONNX) or llama.cpp (GGUF).

Usage:  python python/bake_off/inspect_repos.py
"""
from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "bench" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

CANDIDATES = {
    "tts": [
        "hexgrad/Kokoro-82M",
        "onnx-community/Kokoro-82M-v1.0-ONNX",
        "ai4bharat/indic-parler-tts",
    ],
    "asr": [
        "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large",
        "ai4bharat/indic-conformer-600m-multilingual",
        "OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
        "Oriserve/Whisper-Hindi2Hinglish-Prime",
        "vasista22/whisper-hindi-small",
        "collabora/whisper-small-hindi",
    ],
    "llm": [
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3-4B-Instruct-2507",
        "unsloth/Qwen3.5-4B-GGUF",
        "HuggingFaceTB/SmolLM3-3B",
        "ggml-org/SmolLM3-3B-GGUF",
        "ibm-granite/granite-4.0-micro",
        "ibm-granite/granite-4.0-micro-GGUF",
        "sarvamai/sarvam-1",
        "sarvamai/sarvam-1-v0.5",
        "mlx-community/Qwen3.5-4B-4bit",
        "mlx-community/SmolLM3-3B-4bit",
    ],
}

INTERESTING_EXT = (".onnx", ".gguf", ".safetensors", ".bin", ".pt", ".npz", ".nemo")


def human(n: int | None) -> str:
    if not n:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def main() -> int:
    api = HfApi()
    out = {}
    for group, repos in CANDIDATES.items():
        print(f"\n{'='*72}\n{group.upper()}\n{'='*72}")
        for rid in repos:
            rec: dict = {"id": rid, "group": group}
            try:
                info = api.model_info(rid, files_metadata=True)
            except Exception as e:
                print(f"\n  {rid}\n    UNAVAILABLE: {type(e).__name__}: {str(e)[:120]}")
                rec["error"] = f"{type(e).__name__}: {e}"
                out[rid] = rec
                continue

            cd = info.card_data or {}
            lic = cd.get("license") if isinstance(cd, dict) else getattr(cd, "license", None)
            files = [(s.rfilename, s.size) for s in (info.siblings or [])]
            weights = [(n, s) for n, s in files if n.endswith(INTERESTING_EXT)]
            total = sum(s or 0 for _, s in weights)

            rec.update(
                license=lic,
                gated=bool(info.gated),
                downloads=info.downloads,
                total_weight_bytes=total,
                n_files=len(files),
                weight_files=[{"name": n, "bytes": s} for n, s in sorted(
                    weights, key=lambda x: -(x[1] or 0))[:30]],
                all_files_sample=[n for n, _ in files][:40],
            )
            print(f"\n  {rid}")
            print(f"    license={lic}  gated={bool(info.gated)}  "
                  f"weights_total={human(total)}  files={len(files)}")
            for n, s in sorted(weights, key=lambda x: -(x[1] or 0))[:8]:
                print(f"      {human(s):>8}  {n}")
            if not weights:
                print(f"      (no weight files matched; sample: {[n for n,_ in files][:6]})")
            out[rid] = rec

    (OUT / "candidate_repos.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}/candidate_repos.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
