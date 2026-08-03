#!/usr/bin/env python
"""G7's quality-delta cells for the GPU path: same behavioural eval, via server.

`python/lora/eval_adapter.py` measures the LoRA's behavioural win (emoji,
markdown, reply length, degeneracy) with MLX locally — that is the G2
artifact. This probe reruns the SAME metrics on the SAME held-out prompts
against a live OpenAI-compatible server, so the four-cell table §7 asks for
(base vs LoRA × fp16 vs 4-bit) can be filled for the *served* model, and
quantisation damage is measured rather than assumed.

The metric functions are imported from eval_adapter, not copied: a fork of the
degeneracy detector would drift, and then the CPU and GPU columns would be
measuring different things while using the same words.

Usage (run once per server configuration, label each):
  python python/bench/vllm_behaviour_eval.py \
      --url http://127.0.0.1:8000/v1/chat/completions \
      --model hindi --label lora_bf16 --out bench/results/modea/behaviour_lora_bf16.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from lora.eval_adapter import assert_held_out, load_eval, stats  # noqa: E402

SYSTEM_HI = (
    "तुम एक दोस्ताना हिंदी वॉइस असिस्टेंट हो। तुम्हारे जवाब बोलचाल की हिंदी में हों, "
    "छोटे और स्वाभाविक — ज़्यादा से ज़्यादा दो वाक्य। सूचियाँ, बुलेट पॉइंट, इमोजी या "
    "मार्कडाउन कभी इस्तेमाल मत करो, क्योंकि तुम्हारा जवाब बोलकर सुनाया जाएगा। "
    "अगर उपयोगकर्ता हिंग्लिश में बात करे तो तुम भी वैसे ही जवाब दो।"
)


def ask(url: str, model: str, turn: str, max_tokens: int) -> tuple[str, float]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_HI},
                     {"role": "user", "content": turn}],
        "max_tokens": max_tokens,
        # Greedy, so the base-vs-LoRA and fp16-vs-4bit comparisons are not
        # confounded by sampling noise. eval_adapter.py does the same.
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    ms = (time.perf_counter() - t0) * 1000.0
    return (d["choices"][0]["message"].get("content") or "").strip(), ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="hindi")
    ap.add_argument("--label", required=True,
                    help="e.g. base_bf16 / lora_bf16 / lora_awq")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompts = load_eval()
    assert_held_out(prompts)

    recs = []
    for i, p in enumerate(prompts):
        try:
            reply, ms = ask(args.url, args.model, p["turn"], args.max_tokens)
        except Exception as e:
            print(f"  [{i+1:>2}] REQUEST FAILED: {type(e).__name__}: {e}")
            return 1
        s = stats(reply)
        s.update({"id": p.get("id", i), "reply": reply, "latency_ms": round(ms, 1)})
        recs.append(s)
        flag = " DEGENERATE" if s["degenerate"] else ""
        print(f"  [{i+1:>2}] {s['n_words']:>3}w emoji={int(s['has_emoji'])} "
              f"md={int(s['has_markdown'])}{flag} | {reply[:46]}")

    n = len(recs)
    summary = {
        "label": args.label,
        "model_field": args.model,
        "n": n,
        "emoji_pct": round(100 * sum(r["has_emoji"] for r in recs) / n, 1),
        "markdown_pct": round(100 * sum(r["has_markdown"] for r in recs) / n, 1),
        "degenerate_pct": round(100 * sum(r["degenerate"] for r in recs) / n, 1),
        "mean_words": round(sum(r["n_words"] for r in recs) / n, 1),
        "mean_deva_ratio": round(sum(r["deva_ratio"] for r in recs) / n, 4),
        # Clean = the G2 definition: no emoji, no markdown, short, not
        # degenerate. Imported behaviourally by reusing stats().
        "clean_pct": round(100 * sum(
            (not r["has_emoji"]) and (not r["has_markdown"])
            and (not r["degenerate"]) and r["n_words"] <= 40
            for r in recs) / n, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": recs},
                              indent=2, ensure_ascii=False))
    print(f"\n  {args.label}: emoji {summary['emoji_pct']}%  "
          f"markdown {summary['markdown_pct']}%  degenerate {summary['degenerate_pct']}%  "
          f"mean {summary['mean_words']} words  clean {summary['clean_pct']}%")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
