#!/usr/bin/env python
"""G4 — barge-in: measure cancellation latency and prove it is real.

§7's barge-in protocol asks for onset -> last-sample-emitted, >= 30 trials,
p50/p95 and a success rate, and — the part that actually matters — confirmation
that **the LLM request was cancelled, not merely muted**.

Muting is easy and worthless. The server keeps decoding to `max_tokens`, the KV
slot stays occupied, and the next turn queues behind audio nobody will ever
hear. So this probe verifies the server side rather than trusting the client:

  1. Start a streaming completion with a large `max_tokens`.
  2. After the reply is under way, abort the HTTP connection — exactly what the
     Rust orchestrator does on `VadEvent::BargeIn` (it drops the response body).
  3. Poll llama.cpp's `/slots` until the slot leaves the processing state, and
     read `n_decoded` from `/metrics` before and after.

A cancelled request stops advancing `n_decoded` almost immediately. A muted one
keeps climbing to `max_tokens`. The difference between those two curves is the
evidence for this gate.

Usage:
  python python/bench/bargein_probe.py --trials 30
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SYSTEM_HI = (
    "तुम एक दोस्ताना हिंदी वॉइस असिस्टेंट हो। जवाब बोलचाल की हिंदी में दो।"
)
# Deliberately a prompt that invites a long answer, so an uncancelled request
# would keep decoding for many seconds and the difference is unmistakable.
LONG_PROMPT = "मुझे भारत के इतिहास के बारे में विस्तार से बताओ।"


def get_json(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def get_text(url: str, timeout: float = 5.0) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:
        return ""


def metric_n_decoded(base: str) -> float | None:
    """Read llama.cpp's cumulative decoded-token counter from /metrics."""
    txt = get_text(f"{base}/metrics")
    for line in txt.splitlines():
        if line.startswith("llamacpp:tokens_predicted_total"):
            try:
                return float(line.split()[-1])
            except (ValueError, IndexError):
                return None
    return None


def slots_busy(base: str) -> int | None:
    s = get_json(f"{base}/slots")
    if not isinstance(s, list):
        return None
    return sum(1 for x in s if x.get("is_processing"))


def one_trial(base: str, chat_url: str, speak_ms: float, max_tokens: int) -> dict:
    """Start a stream, let it run `speak_ms`, then abort like the orchestrator."""
    body = json.dumps({
        "model": "local",
        "messages": [{"role": "system", "content": SYSTEM_HI},
                     {"role": "user", "content": LONG_PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()

    req = urllib.request.Request(chat_url, data=body,
                                 headers={"Content-Type": "application/json"})
    t_start = time.perf_counter()
    first_token_ms = None
    tokens_seen = 0
    resp = urllib.request.urlopen(req, timeout=60)

    # Stream until we have real audio-worthy output and speak_ms has elapsed.
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data: "):
            continue
        payload = s[6:]
        if payload == "[DONE]":
            break
        try:
            d = json.loads(payload)
        except json.JSONDecodeError:
            continue
        delta = (d.get("choices") or [{}])[0].get("delta", {}) or {}
        if delta.get("content"):
            tokens_seen += 1
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - t_start) * 1000.0
        if first_token_ms is not None and \
           (time.perf_counter() - t_start) * 1000.0 >= speak_ms:
            break

    if first_token_ms is None:
        resp.close()
        return {"ok": False, "reason": "no tokens before barge-in window"}

    decoded_at_onset = metric_n_decoded(base)

    # ---- the barge-in itself -------------------------------------------
    # Closing the response body drops the TCP connection, which is exactly what
    # dropping the `bytes_stream` does in llm.rs. This is the action under test.
    t_onset = time.perf_counter()
    resp.close()

    # Poll until the server reports the slot idle.
    released_ms = None
    for _ in range(400):                       # up to ~4 s at 10 ms
        busy = slots_busy(base)
        if busy is not None and busy == 0:
            released_ms = (time.perf_counter() - t_onset) * 1000.0
            break
        time.sleep(0.01)

    time.sleep(0.35)                           # let any runaway decoding show up
    decoded_after = metric_n_decoded(base)

    extra = None
    if decoded_at_onset is not None and decoded_after is not None:
        extra = decoded_after - decoded_at_onset

    return {
        "ok": True,
        "first_token_ms": round(first_token_ms, 2),
        "tokens_before_bargein": tokens_seen,
        "slot_released_ms": round(released_ms, 2) if released_ms is not None else None,
        "tokens_decoded_after_bargein": extra,
        "max_tokens": max_tokens,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--speak-ms", type=float, default=600.0,
                    help="how long the assistant speaks before being interrupted")
    ap.add_argument("--max-tokens", type=int, default=400,
                    help="large on purpose: an uncancelled run would keep going")
    ap.add_argument("--out", default=str(REPO / "bench" / "results" / "bargein" / "bargein.json"))
    args = ap.parse_args()

    chat_url = f"{args.base}/v1/chat/completions"
    if get_json(f"{args.base}/health") is None:
        print(f"llama-server not reachable at {args.base} — start scripts/serve_cpu.sh")
        return 1

    print(f"barge-in probe: {args.trials} trials, interrupting {args.speak_ms:.0f} ms "
          f"into a reply capped at {args.max_tokens} tokens\n")

    trials = []
    for i in range(args.trials):
        try:
            r = one_trial(args.base, chat_url, args.speak_ms, args.max_tokens)
        except Exception as e:
            r = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
        trials.append(r)
        if r.get("ok"):
            print(f"  [{i+1:>3}] released={r['slot_released_ms']:>7.1f}ms  "
                  f"tokens_after={r['tokens_decoded_after_bargein']}  "
                  f"(had emitted {r['tokens_before_bargein']})")
        else:
            print(f"  [{i+1:>3}] FAILED: {r.get('reason')}")
        time.sleep(0.25)

    ok = [t for t in trials if t.get("ok") and t.get("slot_released_ms") is not None]
    rel = sorted(t["slot_released_ms"] for t in ok)
    extras = [t["tokens_decoded_after_bargein"] for t in ok
              if t["tokens_decoded_after_bargein"] is not None]

    def pct(v, p):
        return v[max(int(len(v) * p / 100.0) - 1, 0)] if v else None

    summary = {
        "trials": len(trials),
        "successful": len(ok),
        "success_rate_pct": round(100 * len(ok) / max(len(trials), 1), 1),
        "slot_release_p50_ms": round(statistics.median(rel), 2) if rel else None,
        "slot_release_p95_ms": round(pct(rel, 95), 2) if rel else None,
        "slot_release_max_ms": rel[-1] if rel else None,
        "tokens_decoded_after_bargein_mean": (
            round(sum(extras) / len(extras), 2) if extras else None),
        "tokens_decoded_after_bargein_max": max(extras) if extras else None,
        "max_tokens_requested": args.max_tokens,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"summary": summary, "trials": trials}, indent=2))

    print(f"\n{'='*72}\nBARGE-IN (G4)\n{'='*72}")
    print(f"  trials                       : {summary['trials']}")
    print(f"  success rate                 : {summary['success_rate_pct']} %")
    print(f"  slot release p50 / p95       : "
          f"{summary['slot_release_p50_ms']} / {summary['slot_release_p95_ms']} ms")
    print(f"  tokens decoded after onset   : "
          f"mean {summary['tokens_decoded_after_bargein_mean']}, "
          f"max {summary['tokens_decoded_after_bargein_max']} "
          f"(cap was {args.max_tokens})")
    print("\n  Interpretation: if generation were merely muted rather than")
    print(f"  cancelled, the server would keep decoding toward {args.max_tokens}")
    print("  tokens after onset. A small number here IS the evidence that the")
    print("  request was genuinely aborted server-side.")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
