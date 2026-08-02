#!/usr/bin/env python
"""Query the HF Hub for candidate models and report license + size + downloads.

Ground truth for P1: the build brief's component list is a mid-2026 starting
point, not a commitment. This script checks what actually exists right now, so
the bake-off shortlist is based on reality rather than on recall.

Writes bench/raw/discovery_<slug>.json for each query so the shortlist is
reproducible and auditable.

Usage:  python python/bake_off/discover.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "bench" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

# Licenses we will actually use, per §3 (prefer MIT / Apache-2.0 / CC0 / CC-BY).
PERMISSIVE = {
    "mit", "apache-2.0", "cc0-1.0", "cc-by-4.0", "cc-by-sa-4.0",
    "bsd-3-clause", "bsd-2-clause", "openrail", "cc-by-nc-4.0",
}

QUERIES = [
    # (slug, search string, filter tag or None, limit)
    ("tts_kokoro",       "kokoro",                None, 20),
    ("tts_piper_hindi",  "piper hindi",           None, 15),
    ("tts_indic_parler", "parler-tts indic",      None, 10),
    ("asr_indicconformer", "indicconformer",      None, 20),
    ("asr_ai4bharat",    "ai4bharat conformer",   None, 20),
    ("asr_whisper_hi",   "whisper hindi",         None, 20),
    ("llm_qwen3_4b",     "Qwen3-4B",              None, 20),
    ("llm_qwen25_3b",    "Qwen2.5-3B-Instruct",   None, 20),
    ("llm_indic",        "hindi instruct llm",    None, 25),
    ("llm_sarvam",       "sarvam",                None, 20),
    ("llm_smollm3",      "SmolLM3-3B",            None, 10),
    ("llm_granite_micro", "granite-4.0-micro",    None, 10),
]


def summarize(m) -> dict:
    card = getattr(m, "card_data", None) or {}
    lic = None
    if isinstance(card, dict):
        lic = card.get("license")
    else:
        lic = getattr(card, "license", None)
    if lic is None:
        for t in (getattr(m, "tags", None) or []):
            if t.startswith("license:"):
                lic = t.split(":", 1)[1]
                break
    return {
        "id": m.id,
        "license": lic,
        "downloads": getattr(m, "downloads", None),
        "likes": getattr(m, "likes", None),
        "last_modified": str(getattr(m, "last_modified", "")),
        "pipeline_tag": getattr(m, "pipeline_tag", None),
        "gated": getattr(m, "gated", None),
        "tags": [t for t in (getattr(m, "tags", None) or [])
                 if not t.startswith(("license:", "region:", "arxiv:"))][:12],
    }


def main() -> int:
    api = HfApi()
    all_results = {}
    for slug, q, tag, limit in QUERIES:
        try:
            # NB: huggingface_hub 1.x dropped the `direction` kwarg that every
            # older example passes; `sort="downloads"` is descending by default.
            models = list(api.list_models(search=q, limit=limit,
                                          sort="downloads", cardData=True))
        except Exception as e:  # network hiccup shouldn't kill the whole sweep
            print(f"[{slug}] QUERY FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            all_results[slug] = {"query": q, "error": str(e), "results": []}
            continue

        rows = [summarize(m) for m in models]
        all_results[slug] = {"query": q, "results": rows}
        (OUT / f"discovery_{slug}.json").write_text(json.dumps(rows, indent=2))

        print(f"\n=== {slug}  (search={q!r}, {len(rows)} hits) " + "=" * 20)
        for r in rows[:12]:
            lic = (r["license"] or "?")[:14]
            gate = "GATED" if r["gated"] else "     "
            dl = r["downloads"] or 0
            star = "*" if (r["license"] or "").lower() in PERMISSIVE else " "
            print(f" {star}{gate} {lic:<14} dl={dl:>9,}  {r['id']}")

    (OUT / "discovery_all.json").write_text(json.dumps(all_results, indent=2))
    print(f"\nwrote {OUT}/discovery_*.json")
    print("* = permissive license we can use;  GATED = needs HF_TOKEN (excluded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
