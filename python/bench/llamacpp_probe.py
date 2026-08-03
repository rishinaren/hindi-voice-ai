#!/usr/bin/env python
"""Probe the llama.cpp CPU server: TTFT, throughput, and the prompt-cache win.

This is a fast Python probe used to *choose* the serving configuration. The
authoritative `voice_to_voice_ms` numbers are taken inside the Rust orchestrator
with a monotonic clock, as §7 requires — this script exists to answer "which
server flags should the orchestrator drive?" before writing the Rust client.

The specific question it settles: the P1 bake-off showed ~250 ms of the 586 ms
TTFT was prefill of a system prompt that is byte-identical on every turn. If
llama.cpp's prefix cache eliminates that, it is the single cheapest optimisation
available and belongs first in the ablation.

Usage:
  python python/bench/llamacpp_probe.py --n 12
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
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


def load_prompts(n: int) -> list[str]:
    p = REPO / "data" / "eval" / "hindi_convo_eval.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r["turn"] for r in rows][:n]


def stream_turn(url: str, user: str, cache_prompt: bool, max_tokens: int,
                model: str = "local") -> dict:
    """One streaming request. Returns TTFT and throughput measured client-side."""
    body = json.dumps({
        # llama.cpp ignores this field; vLLM validates it and returns a bare
        # 404 if it does not name a served model. Hardcoding "local" cost a
        # rental: vLLM came up healthy with the LoRA loaded and every request
        # 404'd. Passed in by the caller now.
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_HI},
                     {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
        "cache_prompt": cache_prompt,
        # Without this Qwen3.5 emits a reasoning_content block first and the
        # user hears nothing for hundreds of tokens. See DECISIONS.md D-015.
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()

    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    pieces: list[str] = []
    n_tok = 0
    cached = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except json.JSONDecodeError:
                continue
            delta = (d.get("choices") or [{}])[0].get("delta", {}) or {}
            txt = delta.get("content") or ""
            if txt:
                # First *speakable* token, not the first SSE frame: role-only and
                # empty frames must not be credited as time-to-first-token.
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                pieces.append(txt)
                n_tok += 1
            if d.get("usage"):
                cached = (d["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    total = (time.perf_counter() - t0) * 1000.0
    text = "".join(pieces)
    gen_ms = max(total - (ttft or 0), 1e-6)
    return {
        "ttft_ms": round(ttft or 0.0, 2),
        "total_ms": round(total, 2),
        "n_tokens": n_tok,
        "gen_tps": round(n_tok / (gen_ms / 1000.0), 2) if n_tok else 0.0,
        "cached_tokens": cached,
        "text": text,
    }


def summarize(recs: list[dict]) -> dict:
    tt = sorted(r["ttft_ms"] for r in recs)
    return {
        "n": len(recs),
        "ttft_p50": round(statistics.median(tt), 2),
        "ttft_p90": round(tt[int(len(tt) * 0.9) - 1], 2) if tt else None,
        "ttft_min": tt[0] if tt else None,
        "gen_tps_p50": round(statistics.median(r["gen_tps"] for r in recs), 2),
        "tokens_p50": round(statistics.median(r["n_tokens"] for r in recs), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--model", default="local",
                    help="served model name. llama.cpp ignores it; vLLM 404s "
                         "unless it matches (e.g. 'hindi' for the LoRA module)")
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    prompts = load_prompts(args.n)
    results = {}

    for label, cache in [("cache_prompt=false", False), ("cache_prompt=true", True)]:
        print(f"\n{'='*72}\n{label}\n{'='*72}")
        # One throwaway turn so the prefix is resident before the cached run is
        # timed. Charging the cache-fill to turn #1 would understate the win in
        # the steady state that a conversation actually spends its life in.
        stream_turn(args.url, prompts[0], cache, 8, args.model)
        recs = []
        for p in prompts:
            r = stream_turn(args.url, p, cache, args.max_tokens, args.model)
            recs.append(r)
            print(f"  ttft={r['ttft_ms']:8.1f}ms  tps={r['gen_tps']:6.1f}  "
                  f"tok={r['n_tokens']:>3}  cached={r['cached_tokens']}  "
                  f"| {r['text'][:44]}")
        results[label] = {"summary": summarize(recs), "records": recs}
        s = results[label]["summary"]
        print(f"  -> ttft p50={s['ttft_p50']}ms  p90={s['ttft_p90']}ms  "
              f"gen={s['gen_tps_p50']} tok/s")

    (OUT / "llamacpp_probe.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    a = results["cache_prompt=false"]["summary"]
    b = results["cache_prompt=true"]["summary"]
    print(f"\n{'='*72}\nPROMPT-CACHE ABLATION (llama.cpp, CPU, Q4_K_M)\n{'='*72}")
    print(f"{'config':<24}{'TTFT p50':>11}{'TTFT p90':>11}{'gen tok/s':>11}")
    print("-" * 72)
    print(f"{'no prefix cache':<24}{a['ttft_p50']:>11.1f}{a['ttft_p90']:>11.1f}{a['gen_tps_p50']:>11.1f}")
    print(f"{'prefix cache on':<24}{b['ttft_p50']:>11.1f}{b['ttft_p90']:>11.1f}{b['gen_tps_p50']:>11.1f}")
    if b["ttft_p50"] > 0:
        print(f"\n  TTFT speedup from prefix caching: "
              f"{a['ttft_p50'] / b['ttft_p50']:.2f}x  "
              f"({a['ttft_p50'] - b['ttft_p50']:.0f} ms saved per turn)")
    print(f"\nwrote {(OUT/'llamacpp_probe.json').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
