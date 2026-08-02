#!/usr/bin/env python
"""Fetch the FLEURS Hindi dev slice: real Hindi speech + ground-truth transcripts.

Why this dataset: G-quality requires an honest Hindi WER number, and WER measured
on TTS-synthesised audio is not honest — synthetic speech is markedly easier than
real speech, so it would flatter every ASR candidate. FLEURS hi_in is real
recorded human speech with reference transcripts, CC-BY-4.0, and the dev slice is
only 132 MB, which this disk can afford.

Only the *dev* split is fetched. train (1.3 GB) is not needed and would not fit.

Usage:  python scripts/fetch_fleurs_hi.py
"""
from __future__ import annotations

import csv
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "data" / "fleurs_hi"
DEST.mkdir(parents=True, exist_ok=True)

# FLEURS TSV columns (no header in the file).
COLS = ["id", "filename", "raw_transcription", "transcription",
        "words", "speaker_id", "gender"]


def main() -> int:
    print("fetching dev.tsv ...")
    tsv = hf_hub_download("google/fleurs", "data/hi_in/dev.tsv",
                          repo_type="dataset", local_dir=str(DEST / "_dl"))
    print("fetching dev.tar.gz (132 MB) ...")
    tar = hf_hub_download("google/fleurs", "data/hi_in/audio/dev.tar.gz",
                          repo_type="dataset", local_dir=str(DEST / "_dl"))

    audio_dir = DEST / "audio"
    audio_dir.mkdir(exist_ok=True)
    print("extracting ...")
    with tarfile.open(tar) as t:
        t.extractall(audio_dir, filter="data")

    rows = []
    with open(tsv, encoding="utf-8") as f:
        for parts in csv.reader(f, delimiter="\t"):
            if len(parts) < len(COLS):
                continue
            rows.append(dict(zip(COLS, parts)))

    # Keep only rows whose wav actually landed on disk.
    found = {p.name: p for p in audio_dir.rglob("*.wav")}
    kept = []
    for r in rows:
        p = found.get(r["filename"])
        if p:
            r["path"] = str(p.relative_to(REPO))
            kept.append(r)

    out = DEST / "dev_manifest.tsv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "path", "transcription",
                                          "raw_transcription", "gender"],
                           delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)

    print(f"\n  tsv rows          : {len(rows)}")
    print(f"  wavs on disk      : {len(found)}")
    print(f"  manifest entries  : {len(kept)}")
    print(f"  manifest          : {out.relative_to(REPO)}")
    if kept:
        print(f"\n  sample: {kept[0]['transcription'][:80]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
