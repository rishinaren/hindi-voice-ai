#!/usr/bin/env python
"""Stage 2 of the LLM bake-off: real Hindi generation, quality + latency.

Stage 1 (tokenizer_fertility.py) ranked candidates by how many decode steps a
Hindi reply costs. That is necessary but not sufficient: a model with a superb
Indic tokenizer is useless if it cannot hold a Hindi conversation. This stage
generates against the held-out Hindi/Hinglish eval set and measures both halves.

Latency metrics (these feed the voice_to_voice budget directly):
  ttft_ms         — prompt submitted -> first token emitted. This is the number
                    that matters for voice: TTS can start on the first clause,
                    so the user hears audio a fixed offset after TTFT, NOT after
                    the whole reply is generated.
  prefill_tps     — prompt processing throughput
  gen_tps         — decode throughput
  peak_rss_gb     — peak memory, which is a hard constraint on a 16 GB laptop

Quality proxies (automatic, so they are reproducible; human reading follows):
  deva_ratio      — fraction of letter characters that are Devanagari. A model
                    that answers Hindi in English scores ~0 and is disqualified
                    regardless of how fast it is.
  latin_ratio     — Latin letters, expected to be small-but-nonzero for Hinglish
  n_sentences     — reply length in sentences; the brief caps spoken replies at
                    1-3, and long replies destroy the latency story
  repeat_ratio    — degenerate-repetition detector (repeated 5-grams)

Usage:
  python python/bake_off/llm_bakeoff.py --models models/mlx/qwen3.5-2b-4bit ...
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "bench" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

# The assistant persona. Short spoken-register replies are a *latency* decision
# as much as a style one: every extra sentence is ~20-40 more decode steps.
SYSTEM_HI = (
    "तुम एक दोस्ताना हिंदी वॉइस असिस्टेंट हो। तुम्हारे जवाब बोलचाल की हिंदी में हों, "
    "छोटे और स्वाभाविक — ज़्यादा से ज़्यादा दो वाक्य। सूचियाँ, बुलेट पॉइंट, इमोजी या "
    "मार्कडाउन कभी इस्तेमाल मत करो, क्योंकि तुम्हारा जवाब बोलकर सुनाया जाएगा। "
    "अगर उपयोगकर्ता हिंग्लिश में बात करे तो तुम भी वैसे ही जवाब दो।"
)

DEVA = re.compile(r"[ऀ-ॿ꣠-ꣿ]")
LATIN = re.compile(r"[A-Za-z]")
SENT_END = re.compile(r"[।?!.]+")
# Markdown and emoji are correctness bugs here, not style nits: this text is fed
# straight to a TTS engine, which will either read "asterisk asterisk" aloud or
# stall on an unpronounceable codepoint.
MARKDOWN = re.compile(r"(\*\*|^\s*[-*]\s|^\s*\d+\.\s|```|#{1,6}\s|\[.+?\]\(.+?\))", re.M)
EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF←-⇿⬀-⯿️]")


def text_stats(s: str) -> dict:
    # Devanagari matras (ि ा ी ु ...) are Unicode category Mn/Mc, not L. Counting
    # only category-L characters in the denominator while the DEVA regex matches
    # the whole block yields ratios above 1.0. Script coverage must count letters
    # AND combining marks on both sides of the fraction.
    script_chars = [c for c in s if unicodedata.category(c)[0] in ("L", "M")]
    n_script = max(len(script_chars), 1)
    deva = sum(1 for c in script_chars if DEVA.match(c))
    latin = sum(1 for c in script_chars if LATIN.match(c))
    sents = [x for x in SENT_END.split(s) if x.strip()]
    words = s.split()
    grams = [" ".join(words[i:i + 5]) for i in range(max(len(words) - 4, 0))]
    repeat = 1 - (len(set(grams)) / len(grams)) if grams else 0.0
    return {
        "deva_ratio": round(deva / n_script, 4),
        "latin_ratio": round(latin / n_script, 4),
        "n_chars": len(s),
        "n_words": len(words),
        "n_sentences": len(sents),
        "repeat_ratio": round(repeat, 4),
        # TTS-hostility flags
        "has_markdown": bool(MARKDOWN.search(s)),
        "n_emoji": len(EMOJI.findall(s)),
    }


def load_eval(limit: int | None) -> list[dict]:
    p = REPO / "data" / "eval" / "hindi_convo_eval.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def run_model(path: str, prompts: list[dict], max_tokens: int, warmup: int) -> dict:
    from mlx_lm import load, stream_generate
    import mlx.core as mx

    t0 = time.perf_counter()
    model, tokenizer = load(path)
    load_s = time.perf_counter() - t0

    def build(turn: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM_HI},
                {"role": "user", "content": turn}]
        try:
            return tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False,
                enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False)

    # Warm up: first call pays kernel compilation and lazy-alloc costs that would
    # otherwise be charged to prompt #1 and inflate its TTFT.
    for i in range(warmup):
        for _ in stream_generate(model, tokenizer, build(prompts[0]["turn"]),
                                 max_tokens=8):
            pass

    recs = []
    for row in prompts:
        mx.clear_cache()
        p = build(row["turn"])
        t_start = time.perf_counter()
        ttft = None
        pieces, last = [], None
        for resp in stream_generate(model, tokenizer, p, max_tokens=max_tokens):
            if ttft is None:
                ttft = (time.perf_counter() - t_start) * 1000.0
            pieces.append(resp.text)
            last = resp
        total_ms = (time.perf_counter() - t_start) * 1000.0
        text = "".join(pieces).strip()
        rec = {
            "id": row["id"], "register": row["register"], "intent": row["intent"],
            "prompt": row["turn"], "output": text,
            "ttft_ms": round(ttft or 0.0, 2),
            "total_ms": round(total_ms, 2),
            "prompt_tokens": getattr(last, "prompt_tokens", None),
            "gen_tokens": getattr(last, "generation_tokens", None),
            "prefill_tps": round(getattr(last, "prompt_tps", 0.0) or 0.0, 2),
            "gen_tps": round(getattr(last, "generation_tps", 0.0) or 0.0, 2),
            "peak_gb": round((getattr(last, "peak_memory", 0.0) or 0.0), 3),
            "finish_reason": getattr(last, "finish_reason", None),
            **text_stats(text),
        }
        recs.append(rec)
        print(f"    {row['id']} ttft={rec['ttft_ms']:7.1f}ms gen={rec['gen_tps']:6.1f}tps "
              f"tok={rec['gen_tokens']:>4} deva={rec['deva_ratio']:.2f} "
              f"{'MD' if rec['has_markdown'] else '  '}{'E' if rec['n_emoji'] else ' '} "
              f"| {text[:58].replace(chr(10),' ')}")
    return {"load_s": round(load_s, 2), "records": recs}


def agg(recs: list[dict]) -> dict:
    def med(k):
        vals = [r[k] for r in recs if isinstance(r.get(k), (int, float))]
        return round(statistics.median(vals), 3) if vals else None
    hi = [r for r in recs if r["register"] == "hindi"]
    return {
        "n": len(recs),
        "ttft_ms_p50": med("ttft_ms"),
        "ttft_ms_p90": round(sorted(r["ttft_ms"] for r in recs)[int(len(recs) * 0.9)], 2),
        "gen_tps_p50": med("gen_tps"),
        "prefill_tps_p50": med("prefill_tps"),
        "gen_tokens_p50": med("gen_tokens"),
        "prompt_tokens_p50": med("prompt_tokens"),
        "peak_gb_max": round(max((r["peak_gb"] or 0) for r in recs), 3),
        "deva_ratio_mean_hindi": round(
            sum(r["deva_ratio"] for r in hi) / max(len(hi), 1), 4),
        "n_sentences_p50": med("n_sentences"),
        "n_words_p50": med("n_words"),
        "repeat_ratio_max": round(max(r["repeat_ratio"] for r in recs), 4),
        "truncated": sum(1 for r in recs if r["finish_reason"] == "length"),
        "pct_with_markdown": round(100 * sum(r["has_markdown"] for r in recs) / max(len(recs), 1), 1),
        "pct_with_emoji": round(100 * sum(r["n_emoji"] > 0 for r in recs) / max(len(recs), 1), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tag", default="llm_bakeoff")
    args = ap.parse_args()

    prompts = load_eval(args.limit)
    print(f"eval set: {len(prompts)} prompts "
          f"({sum(1 for p in prompts if p['register']=='hinglish')} Hinglish)\n")

    out = {}
    for m in args.models:
        name = Path(m).name
        print(f"\n{'='*84}\n{name}\n{'='*84}")
        try:
            res = run_model(m, prompts, args.max_tokens, args.warmup)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {str(e)[:200]}")
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        res["summary"] = agg(res["records"])
        out[name] = res
        s = res["summary"]
        print(f"\n  -> ttft_p50={s['ttft_ms_p50']}ms gen_tps={s['gen_tps_p50']} "
              f"deva={s['deva_ratio_mean_hindi']:.2f} words_p50={s['n_words_p50']} "
              f"peak={s['peak_gb_max']}GB load={res['load_s']}s")

    dest = OUT / f"{args.tag}.json"
    prev = json.loads(dest.read_text()) if dest.exists() else {}
    prev.update(out)
    dest.write_text(json.dumps(prev, indent=2, ensure_ascii=False))

    print(f"\n{'='*100}\nLLM BAKE-OFF SUMMARY\n{'='*100}")
    print(f"{'model':<26}{'ttft p50':>10}{'gen tps':>9}{'prefill':>9}"
          f"{'gen tok':>9}{'deva':>7}{'words':>7}{'md%':>6}{'emoji%':>8}{'peak GB':>9}")
    print("-" * 100)
    for name, r in prev.items():
        if "error" in r:
            print(f"{name:<26}  FAILED: {r['error'][:60]}")
            continue
        s = r["summary"]
        print(f"{name:<26}{s['ttft_ms_p50']:>10.1f}{s['gen_tps_p50']:>9.1f}"
              f"{s['prefill_tps_p50']:>9.1f}{s['gen_tokens_p50']:>9.0f}"
              f"{s['deva_ratio_mean_hindi']:>7.2f}{s['n_words_p50']:>7.0f}"
              f"{s['pct_with_markdown']:>6.0f}{s['pct_with_emoji']:>8.0f}"
              f"{s['peak_gb_max']:>9.2f}")
    print(f"\nwrote {dest.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
