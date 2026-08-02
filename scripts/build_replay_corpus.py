#!/usr/bin/env python
"""Build the fixed replay corpus for the §7 latency harness.

§7 asks for "real spoken Hindi input (record a fixed set of ~25 utterances,
replay through a virtual mic for repeatability, plus >= 20 genuinely live
turns)". Two things about this build make that need adapting, and both are
stated rather than papered over:

1. **FLEURS is long-form read speech, not conversation.** Measured over the 239
   dev utterances: median 10.3 s, max 26.3 s, only 10 under 5 s. A voice
   assistant answers 2-4 second turns. Benchmarking latency on 10-second
   monologues would measure the wrong workload — ASR time scales with utterance
   length, so it would inflate every number and flatter nothing.

2. **No microphone recordings of the author exist**, so the "fixed set of 25
   recorded utterances" is synthesised instead.

So the corpus has two parts, kept separate and reported separately:

  `real_short/`  — the FLEURS dev utterances under 8 s. **Genuine human speech.**
                   The honest control: whatever the synthetic set says about
                   ASR, this is what real microphone audio does.

  `synth_convo/` — the 30 held-out conversational prompts from
                   `data/eval/hindi_convo_eval.jsonl`, synthesised with Kokoro
                   voice `hm_omega` (male). Deliberately a *different* voice from
                   the assistant's `hf_alpha` (female), so a barge-in test cannot
                   accidentally be the assistant triggering itself.

**The caveat that must travel with any number from `synth_convo`:** TTS audio is
cleaner than real microphone audio — no room, no noise, no coarticulation
sloppiness — so ASR is easier on it and its WER is optimistic. The real-speech
WER on FLEURS (12.46 %, `bench/raw/asr_bakeoff.json`) is the number to quote for
accuracy. The synthetic set exists for *latency repeatability*, where audio
realism matters far less than holding the input byte-identical across runs.

Usage:  python scripts/build_replay_corpus.py
"""
from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "replay"
TTS_URL = "http://127.0.0.1:8090/synth"
TARGET_SR = 16_000
MAX_REAL_SECONDS = 8.0
REPLAY_VOICE = "hm_omega"


def synth(text: str, voice: str) -> np.ndarray:
    req = urllib.request.Request(
        TTS_URL,
        data=json.dumps({"text": text, "voice": voice}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        pcm = np.frombuffer(r.read(), dtype="<f4")
        sr = int(r.headers.get("X-Sample-Rate", 24000))
    return resample(pcm, sr, TARGET_SR)


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or x.size == 0:
        return x.astype(np.float32)
    n_out = int(round(x.size * dst / src))
    idx = np.linspace(0, x.size - 1, n_out)
    return np.interp(idx, np.arange(x.size), x).astype(np.float32)


def build_real_short() -> int:
    dest = OUT / "real_short"
    dest.mkdir(parents=True, exist_ok=True)
    man = REPO / "data" / "fleurs_hi" / "dev_manifest.tsv"
    rows = list(csv.DictReader(open(man, encoding="utf-8"), delimiter="\t"))

    kept, seen = [], set()
    for r in rows:
        p = REPO / r["path"]
        if not p.exists():
            continue
        info = sf.info(p)
        if info.duration > MAX_REAL_SECONDS:
            continue
        # FLEURS repeats sentences across speakers; keep one per sentence so a
        # single utterance cannot dominate the latency distribution.
        key = r["transcription"].strip()
        if key in seen:
            continue
        seen.add(key)

        audio, sr = sf.read(p, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(1)
        audio = resample(audio, sr, TARGET_SR)
        out = dest / f"{len(kept):03d}_{r['id']}.wav"
        sf.write(out, audio, TARGET_SR, subtype="PCM_16")
        kept.append({"file": out.name, "seconds": round(len(audio) / TARGET_SR, 3),
                     "transcription": r["transcription"]})

    (dest / "manifest.json").write_text(
        json.dumps({"source": "FLEURS hi_in dev (CC-BY-4.0), real human speech",
                    "max_seconds": MAX_REAL_SECONDS, "n": len(kept),
                    "utterances": kept}, indent=2, ensure_ascii=False))
    total = sum(u["seconds"] for u in kept)
    print(f"  real_short : {len(kept)} utterances, "
          f"{total:.1f}s total, mean {total/max(len(kept),1):.2f}s")
    return len(kept)


def build_synth_convo() -> int:
    dest = OUT / "synth_convo"
    dest.mkdir(parents=True, exist_ok=True)
    src = REPO / "data" / "eval" / "hindi_convo_eval.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]

    kept = []
    for i, r in enumerate(rows):
        audio = synth(r["turn"], REPLAY_VOICE)
        if audio.size == 0:
            print(f"    skip {r['id']}: empty synthesis")
            continue
        out = dest / f"{i:03d}_{r['id']}.wav"
        sf.write(out, audio, TARGET_SR, subtype="PCM_16")
        kept.append({"file": out.name, "id": r["id"], "register": r["register"],
                     "seconds": round(audio.size / TARGET_SR, 3), "text": r["turn"]})

    (dest / "manifest.json").write_text(
        json.dumps({"source": f"Kokoro TTS, voice {REPLAY_VOICE} (synthetic)",
                    "caveat": "TTS audio is cleaner than a real microphone, so ASR "
                              "accuracy on this set is optimistic. Quote the FLEURS "
                              "real-speech WER for accuracy; this set exists for "
                              "latency repeatability.",
                    "voice": REPLAY_VOICE, "n": len(kept),
                    "utterances": kept}, indent=2, ensure_ascii=False))
    total = sum(u["seconds"] for u in kept)
    print(f"  synth_convo: {len(kept)} utterances, "
          f"{total:.1f}s total, mean {total/max(len(kept),1):.2f}s")
    return len(kept)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("building replay corpus ...")
    n_real = build_real_short()
    try:
        n_syn = build_synth_convo()
    except Exception as e:
        print(f"  synth_convo FAILED ({type(e).__name__}: {e}) — "
              f"is the TTS service running on 8090?")
        n_syn = 0
    print(f"\n  -> {OUT.relative_to(REPO)}  ({n_real} real + {n_syn} synthetic)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
