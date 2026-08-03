#!/usr/bin/env python
"""Held-out evaluation: base model vs LoRA adapter.

G2 requires "a measurable win vs. the base model on a held-out Hindi
conversational eval". This measures that win on the four things the adapter was
actually trained to fix, all of which were quantified on the base model in P1:

    emoji rate       57 %      unpronounceable; stalls or confuses the TTS G2P
    markdown rate    33 %      '**' is read aloud or chokes the G2P
    reply length     29 words  brief asks for 1-2 spoken sentences
    Devanagari ratio 0.99      already good; must NOT regress

The eval set (`data/eval/hindi_convo_eval.jsonl`, 30 prompts) is **held out**:
`python/lora/build_dataset.py` explicitly filters it out of the training prompt
bank and asserts the disjointness. Base and adapter see identical prompts,
identical decoding parameters, and a fixed seed.

Latency is reported too, because a quality win that costs throughput is not a
win for this project: shorter replies mean fewer decode steps, so the adapter
should be *faster* end-to-end even at identical tokens/sec.

Usage:
  python python/lora/eval_adapter.py \
      --model models/mlx/qwen3.5-2b-4bit \
      --adapter models/adapters/hindi-voice-lora
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "bench" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

SYSTEM_HI = (
    "तुम एक दोस्ताना हिंदी वॉइस असिस्टेंट हो। तुम्हारे जवाब बोलचाल की हिंदी में हों, "
    "छोटे और स्वाभाविक — ज़्यादा से ज़्यादा दो वाक्य। सूचियाँ, बुलेट पॉइंट, इमोजी या "
    "मार्कडाउन कभी इस्तेमाल मत करो, क्योंकि तुम्हारा जवाब बोलकर सुनाया जाएगा। "
    "अगर उपयोगकर्ता हिंग्लिश में बात करे तो तुम भी वैसे ही जवाब दो।"
)

DEVA = re.compile(r"[ऀ-ॿ]")
EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U0000FE00-\U0000FE0F\U0001F900-\U0001F9FF]")
MD = re.compile(r"(\*\*|\*|__|`{1,3}|^#{1,6}\s|^\s*[-•]\s|^\s*\d+[.)]\s)", re.M)
SENT = re.compile(r"[।?!.]+")


def stats(text: str) -> dict:
    script = [c for c in text if unicodedata.category(c)[0] in ("L", "M")]
    n = max(len(script), 1)
    words = text.split()

    # Degeneracy detection. Added AFTER the first adapter shipped a reply that
    # repeated "बस" forty-one times and the summary scored it as 100 % clean —
    # it contained no emoji and no markdown, so every metric that existed at the
    # time was satisfied by text a human would call broken. Same failure shape
    # as the TTS leading-silence bug (D-016): the metric was fine, it just did
    # not measure the thing that went wrong.
    max_run = 1
    run = 1
    for i in range(1, len(words)):
        run = run + 1 if words[i] == words[i - 1] else 1
        max_run = max(max_run, run)
    grams = [" ".join(words[i:i + 4]) for i in range(max(len(words) - 3, 0))]
    rep4 = 1 - len(set(grams)) / len(grams) if grams else 0.0
    degenerate = max_run >= 3 or rep4 > 0.3

    return {
        "n_words": len(words),
        "n_sentences": len([s for s in SENT.split(text) if s.strip()]),
        "deva_ratio": round(sum(1 for c in script if DEVA.match(c)) / n, 4),
        "has_emoji": bool(EMOJI.search(text)),
        "has_markdown": bool(MD.search(text)),
        "max_word_run": max_run,
        "repeat_4gram": round(rep4, 4),
        "degenerate": degenerate,
    }


def load_eval() -> list[dict]:
    p = REPO / "data" / "eval" / "hindi_convo_eval.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def assert_held_out(prompts: list[dict]) -> None:
    """Fail loudly if any eval prompt leaked into training.

    A contaminated eval makes the whole G2 comparison meaningless, and the
    failure mode is silent — the numbers just look better. Checking is cheap.
    """
    train = REPO / "data" / "sft" / "train.jsonl"
    if not train.exists():
        return
    seen = set()
    for line in train.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for m in json.loads(line)["messages"]:
            if m["role"] == "user":
                seen.add(m["content"].strip())
    leaked = [p["id"] for p in prompts if p["turn"].strip() in seen]
    if leaked:
        raise SystemExit(
            f"FATAL: {len(leaked)} eval prompts appear in training data: {leaked}. "
            f"The base-vs-adapter comparison would be invalid.")
    print(f"  held-out check: OK, 0 of {len(prompts)} eval prompts appear in training\n")


def run(model_path: str, adapter: str | None, prompts: list[dict],
        max_tokens: int, seed: int) -> dict:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    mx.random.seed(seed)
    model, tokenizer = load(model_path, adapter_path=adapter)

    def build(turn: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM_HI},
                {"role": "user", "content": turn}]
        try:
            return tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False)

    # Warm up so kernel compilation is not charged to prompt #1.
    for _ in stream_generate(model, tokenizer, build(prompts[0]["turn"]), max_tokens=8):
        pass

    recs = []
    for row in prompts:
        mx.clear_cache()
        # Greedy (temp=0) so the comparison is deterministic and any difference
        # is the adapter, not the sampler.
        sampler = make_sampler(temp=0.0)
        t0 = time.perf_counter()
        ttft = None
        pieces, last = [], None
        for r in stream_generate(model, tokenizer, build(row["turn"]),
                                 max_tokens=max_tokens, sampler=sampler):
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000.0
            pieces.append(r.text)
            last = r
        text = "".join(pieces).strip()
        recs.append({
            "id": row["id"], "register": row["register"], "prompt": row["turn"],
            "output": text,
            "ttft_ms": round(ttft or 0.0, 2),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "gen_tokens": getattr(last, "generation_tokens", 0),
            "gen_tps": round(getattr(last, "generation_tps", 0.0) or 0.0, 2),
            **stats(text),
        })
    return {"records": recs, "summary": summarize(recs)}


def summarize(recs: list[dict]) -> dict:
    n = max(len(recs), 1)
    hi = [r for r in recs if r["register"] == "hindi"]
    return {
        "n": len(recs),
        "pct_emoji": round(100 * sum(r["has_emoji"] for r in recs) / n, 1),
        "pct_markdown": round(100 * sum(r["has_markdown"] for r in recs) / n, 1),
        "words_p50": statistics.median(r["n_words"] for r in recs),
        "words_mean": round(sum(r["n_words"] for r in recs) / n, 1),
        "sentences_p50": statistics.median(r["n_sentences"] for r in recs),
        "gen_tokens_p50": statistics.median(r["gen_tokens"] for r in recs),
        "deva_ratio_hindi": round(
            sum(r["deva_ratio"] for r in hi) / max(len(hi), 1), 4),
        "ttft_ms_p50": round(statistics.median(r["ttft_ms"] for r in recs), 1),
        "total_ms_p50": round(statistics.median(r["total_ms"] for r in recs), 1),
        "gen_tps_p50": round(statistics.median(r["gen_tps"] for r in recs), 2),
        "pct_degenerate": round(100 * sum(r["degenerate"] for r in recs) / n, 1),
        "max_word_run_worst": max(r["max_word_run"] for r in recs),
        # "Clean" now REQUIRES non-degenerate. Without that clause a reply
        # looping one word 41 times scored as clean.
        "pct_clean": round(100 * sum(
            not r["has_emoji"] and not r["has_markdown"]
            and r["n_sentences"] <= 3 and not r["degenerate"]
            for r in recs) / n, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mlx/qwen3.5-2b-4bit")
    ap.add_argument("--adapter", default="models/adapters/hindi-voice-lora")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    prompts = load_eval()
    print(f"held-out eval: {len(prompts)} prompts "
          f"({sum(1 for p in prompts if p['register']=='hinglish')} Hinglish)")
    assert_held_out(prompts)

    print("=== BASE ===")
    base = run(args.model, None, prompts, args.max_tokens, args.seed)
    print("=== LoRA ===")
    lora = run(args.model, args.adapter, prompts, args.max_tokens, args.seed)

    result = {"base": base, "lora": lora, "model": args.model, "adapter": args.adapter}
    (OUT / "lora_eval.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    b, l = base["summary"], lora["summary"]
    print(f"\n{'='*84}\nBASE vs LoRA — held-out Hindi conversational eval "
          f"(n={b['n']}, greedy)\n{'='*84}")
    print(f"{'metric':<30}{'base':>12}{'LoRA':>12}{'change':>16}{'goal':>10}")
    print("-" * 84)

    def row(label, key, goal, fmt="{:.1f}", lower_better=True):
        bv, lv = b[key], l[key]
        if bv == 0:
            change = "—" if lv == 0 else f"+{lv:.1f}"
        else:
            change = f"{(lv - bv) / bv * 100:+.0f}%"
        print(f"{label:<30}{fmt.format(bv):>12}{fmt.format(lv):>12}"
              f"{change:>16}{goal:>10}")

    row("emoji rate (%)", "pct_emoji", "down")
    row("markdown rate (%)", "pct_markdown", "down")
    row("reply length (words, p50)", "words_p50", "down")
    row("sentences (p50)", "sentences_p50", "down")
    row("generated tokens (p50)", "gen_tokens_p50", "down")
    row("Devanagari ratio (Hindi)", "deva_ratio_hindi", "hold", "{:.3f}")
    row("degenerate replies (%)", "pct_degenerate", "down")
    row("worst word repetition", "max_word_run_worst", "down", "{:.0f}")
    row("TTS-clean replies (%)", "pct_clean", "UP")
    row("TTFT p50 (ms)", "ttft_ms_p50", "down")
    row("total gen p50 (ms)", "total_ms_p50", "down")
    row("decode tok/s (p50)", "gen_tps_p50", "hold", "{:.1f}")

    print(f"\nwrote {(OUT/'lora_eval.json').relative_to(REPO)}")
    print("\nSample replies (base -> LoRA):")
    for br, lr in list(zip(base["records"], lora["records"]))[:4]:
        print(f"\n  Q: {br['prompt']}")
        print(f"  BASE: {br['output'][:110]}")
        print(f"  LORA: {lr['output'][:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
