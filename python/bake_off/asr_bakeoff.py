#!/usr/bin/env python
"""ASR bake-off on FLEURS Hindi dev: WER x latency.

§6: *"Pick on WER × latency, not WER alone."* A 6 GB Whisper-large that shaves
2 points of WER is useless in a 480 ms budget, so both axes are measured on the
same 239 real-speech utterances and reported together.

Candidates:
  indicconformer_int8  — 138 MB ONNX, CTC. The streaming-friendly option.
  indicconformer_fp32  — 482 MB ONNX, same model, no quantisation. Quantifies
                         exactly what int8 costs in WER (§7 wants the quality
                         delta from quantisation measured, not assumed).
  whisper_hi_small     — 922 MB, encoder-decoder. Different architecture, useful
                         as an accuracy sanity check on the CTC numbers.

Metrics:
  WER / CER    — word and character error rate vs the FLEURS reference
  rtf          — wall-clock / audio-duration for the full transcribe call
  feat_ms      — time in the log-Mel frontend alone (this is the P6 kernel
                 target, so its share of the budget is worth knowing up front)
  infer_ms     — time in the acoustic model

Usage:
  python python/bake_off/asr_bakeoff.py --limit 100
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
OUT = REPO / "bench" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

PUNCT = re.compile(r"[।॥.,!?;:\"'`\-–—()\[\]{}]")


def normalize(s: str) -> str:
    """Light, symmetric normalisation applied to BOTH reference and hypothesis.

    Deliberately conservative: NFC, strip punctuation, collapse whitespace,
    casefold Latin. It does **not** do number-word expansion or spelling
    normalisation, because aggressive normalisation is the standard way to
    quietly manufacture a better WER.
    """
    s = unicodedata.normalize("NFC", s)
    s = PUNCT.sub(" ", s)
    return " ".join(s.lower().split())


def levenshtein(a: list, b: list) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> tuple[float, int]:
    r = normalize(ref).split()
    h = normalize(hyp).split()
    if not r:
        return (0.0 if not h else 1.0), 0
    return levenshtein(r, h) / len(r), len(r)


def cer(ref: str, hyp: str) -> float:
    r = list(normalize(ref).replace(" ", ""))
    h = list(normalize(hyp).replace(" ", ""))
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)


def load_manifest(limit: int | None) -> list[dict]:
    man = REPO / "data" / "fleurs_hi" / "dev_manifest.tsv"
    with open(man, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    # Deduplicate: FLEURS repeats the same sentence across speakers, and letting
    # one sentence dominate would bias WER toward whatever it happens to contain.
    seen, uniq = set(), []
    for r in rows:
        key = normalize(r["transcription"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return uniq[:limit] if limit else uniq


def run_indicconformer(rows, quant, threads):
    from asr.indicconformer import IndicConformerASR
    import soundfile as sf

    t0 = time.perf_counter()
    asr = IndicConformerASR(quant=quant, intra_threads=threads)
    load_s = time.perf_counter() - t0

    # Warm up so ORT's first-call graph setup isn't charged to utterance #1.
    asr.transcribe(np.zeros(16000, dtype=np.float32))

    recs = []
    for r in rows:
        audio, sr = sf.read(REPO / r["path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(1)
        dur = len(audio) / sr

        t = time.perf_counter(); feats = asr.features(audio); feat_ms = (time.perf_counter()-t)*1000
        t = time.perf_counter(); lp = asr.logprobs(feats);      inf_ms  = (time.perf_counter()-t)*1000
        t = time.perf_counter(); hyp = asr.greedy_decode(lp);   dec_ms  = (time.perf_counter()-t)*1000

        total_ms = feat_ms + inf_ms + dec_ms
        w, nref = wer(r["transcription"], hyp)
        recs.append({
            "id": r["id"], "audio_s": round(dur, 3),
            "feat_ms": round(feat_ms, 2), "infer_ms": round(inf_ms, 2),
            "decode_ms": round(dec_ms, 2), "total_ms": round(total_ms, 2),
            "rtf": round(total_ms / 1000 / dur, 4),
            "wer": round(w, 4), "cer": round(cer(r["transcription"], hyp), 4),
            "n_ref_words": nref, "ref": r["transcription"], "hyp": hyp,
        })
    return load_s, recs


def run_whisper(rows, model_id, threads):
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(threads or 8)
    t0 = time.perf_counter()
    proc = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id).eval()
    load_s = time.perf_counter() - t0

    forced = proc.get_decoder_prompt_ids(language="hi", task="transcribe")
    recs = []
    with torch.inference_mode():
        for r in rows:
            audio, sr = sf.read(REPO / r["path"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(1)
            dur = len(audio) / sr
            t = time.perf_counter()
            feats = proc(audio, sampling_rate=sr, return_tensors="pt").input_features
            feat_ms = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            ids = model.generate(feats, forced_decoder_ids=forced, max_new_tokens=180)
            inf_ms = (time.perf_counter() - t) * 1000
            hyp = proc.batch_decode(ids, skip_special_tokens=True)[0]
            total_ms = feat_ms + inf_ms
            w, nref = wer(r["transcription"], hyp)
            recs.append({
                "id": r["id"], "audio_s": round(dur, 3),
                "feat_ms": round(feat_ms, 2), "infer_ms": round(inf_ms, 2),
                "decode_ms": 0.0, "total_ms": round(total_ms, 2),
                "rtf": round(total_ms / 1000 / dur, 4),
                "wer": round(w, 4), "cer": round(cer(r["transcription"], hyp), 4),
                "n_ref_words": nref, "ref": r["transcription"], "hyp": hyp,
            })
    return load_s, recs


def summarize(recs, load_s, extra=None):
    def med(k):
        return round(statistics.median([r[k] for r in recs]), 3)
    # Corpus WER = total edits / total reference words. This is the standard
    # definition; averaging per-utterance WER over-weights short utterances.
    tot_words = sum(r["n_ref_words"] for r in recs)
    tot_err = sum(r["wer"] * r["n_ref_words"] for r in recs)
    s = {
        "n": len(recs),
        "wer_corpus": round(tot_err / max(tot_words, 1), 4),
        "wer_median_utt": med("wer"),
        "cer_median_utt": med("cer"),
        "rtf_median": med("rtf"),
        "feat_ms_median": med("feat_ms"),
        "infer_ms_median": med("infer_ms"),
        "decode_ms_median": med("decode_ms"),
        "total_ms_median": med("total_ms"),
        "audio_s_median": med("audio_s"),
        "load_s": round(load_s, 2),
        "total_ref_words": tot_words,
    }
    s["feat_pct_of_total"] = round(100 * s["feat_ms_median"] / max(s["total_ms_median"], 1e-9), 1)
    if extra:
        s.update(extra)
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--candidates", nargs="+",
                    default=["indicconformer_int8", "indicconformer_fp32"])
    args = ap.parse_args()

    rows = load_manifest(args.limit)
    print(f"FLEURS hi_in dev: {len(rows)} unique utterances\n")

    results = {}
    dest = OUT / "asr_bakeoff.json"
    if dest.exists():
        results = json.loads(dest.read_text())

    for cand in args.candidates:
        print(f"{'='*74}\n{cand}\n{'='*74}")
        try:
            if cand == "indicconformer_int8":
                load_s, recs = run_indicconformer(rows, "int8", args.threads)
                size_mb = 137.7
            elif cand == "indicconformer_fp32":
                load_s, recs = run_indicconformer(rows, "fp32", args.threads)
                size_mb = 482.1
            elif cand == "whisper_hi_small":
                load_s, recs = run_whisper(rows, "vasista22/whisper-hindi-small", args.threads)
                size_mb = 922.0
            else:
                print(f"  unknown candidate {cand}")
                continue
        except Exception as e:
            import traceback; traceback.print_exc()
            results[cand] = {"error": f"{type(e).__name__}: {e}"}
            continue

        s = summarize(recs, load_s, {"size_mb": size_mb})
        results[cand] = {"summary": s, "records": recs}
        print(f"  WER={s['wer_corpus']*100:.2f}%  CER={s['cer_median_utt']*100:.2f}%  "
              f"RTF={s['rtf_median']:.4f}  feat={s['feat_ms_median']}ms "
              f"({s['feat_pct_of_total']}% of total)  infer={s['infer_ms_median']}ms\n")
        dest.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"{'='*104}\nASR BAKE-OFF — FLEURS hi_in dev, CPU (Apple M3)\n{'='*104}")
    print(f"{'candidate':<24}{'size MB':>9}{'WER %':>8}{'CER %':>8}{'RTF':>9}"
          f"{'feat ms':>9}{'infer ms':>10}{'feat %':>8}{'load s':>8}")
    print("-" * 104)
    for k, v in results.items():
        if "error" in v:
            print(f"{k:<24}  ERROR {v['error'][:60]}")
            continue
        s = v["summary"]
        print(f"{k:<24}{s.get('size_mb',0):>9.1f}{s['wer_corpus']*100:>8.2f}"
              f"{s['cer_median_utt']*100:>8.2f}{s['rtf_median']:>9.4f}"
              f"{s['feat_ms_median']:>9.1f}{s['infer_ms_median']:>10.1f}"
              f"{s['feat_pct_of_total']:>8.1f}{s['load_s']:>8.1f}")
    print(f"\nwrote {dest.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
