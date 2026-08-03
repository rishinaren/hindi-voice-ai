#!/usr/bin/env python
"""Aggregate the Mode A (GPU) ablation rows into the §7 table.

Same rules as aggregate.py (nearest-rank percentiles; incomplete and barged
turns never enter a distribution; the inclusive metric is always shown), on
the row files modea_remote.sh produces. Run locally after the campaign
fetches `bench/results/modea/`.

Usage:
  python python/bench/aggregate_modea.py [--results bench/results/modea]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

ROWS = [
    ("r1_baseline", "Baseline: HF generate() bf16, non-streaming (same GPU)"),
    ("r2_vllm", "+ vLLM serving"),
    ("r3_4bit", "+ 4-bit quantisation"),
    ("r4_streamasr", "+ speculative (streaming) ASR"),
    ("r5_clausetts", "+ clause-level TTS streaming"),
]


def pctl(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    import math
    rank = max(int(math.ceil(p / 100.0 * len(sorted_vals))), 1)
    return sorted_vals[min(rank, len(sorted_vals)) - 1]


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    usable = [r for r in recs if r.get("complete") and not r.get("barged_in")]
    v = sorted(r["voice_to_voice_ms"] for r in usable if r.get("voice_to_voice_ms"))
    if not v:
        return None
    stage = lambda k: [r[k] for r in usable if r.get(k) is not None]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {
        "n": len(v),
        "p50": pctl(v, 50), "p90": pctl(v, 90), "p95": pctl(v, 95),
        "p99": pctl(v, 99), "min": v[0], "max": v[-1],
        "p50_inclusive": pctl(sorted(
            r["end_of_speech_inclusive_ms"] for r in usable
            if r.get("end_of_speech_inclusive_ms")), 50),
        "asr": mean(stage("stage_asr_ms")),
        "llm": mean(stage("stage_llm_ms")),
        "tts": mean(stage("stage_tts_ms")),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "bench" / "results" / "modea"))
    args = ap.parse_args()
    d = Path(args.results)

    manifest = {}
    mpath = d / "manifest.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text())
        print("── manifest ────────────────────────────────────────────────")
        for k in ("gpu", "lora_served_as_adapter", "quant_mode",
                  "served_model_name", "fallbacks", "turns_per_row"):
            print(f"  {k:<24}: {manifest.get(k)}")
        print()

    rows = []
    for key, label in ROWS:
        s = load(d / f"latency_{key}.jsonl")
        rows.append((key, label, s))

    print("── Mode A ablation (voice_to_voice_ms) ─────────────────────")
    print(f"{'configuration':<52}{'n':>4}{'p50':>9}{'p95':>9}"
          f"{'Δ prev':>9}{'cum ×':>7}")
    base_p50 = None
    prev_p50 = None
    for key, label, s in rows:
        if s is None:
            print(f"{label:<52}{'—':>4}{'—':>9}{'—':>9}{'—':>9}{'—':>7}   (missing)")
            continue
        if base_p50 is None:
            base_p50 = s["p50"]
        delta = f"{prev_p50 - s['p50']:+.0f}" if prev_p50 is not None else ""
        cum = f"{base_p50 / s['p50']:.2f}" if s["p50"] else ""
        print(f"{label:<52}{s['n']:>4}{s['p50']:>9.1f}{s['p95']:>9.1f}"
              f"{delta:>9}{cum:>7}")
        prev_p50 = s["p50"]

    final = next((s for k, _, s in reversed(rows) if s), None)
    if final and base_p50:
        print(f"\n  Mode A speedup, baseline → full stack: "
              f"{base_p50 / final['p50']:.2f}×")
        print(f"  final p50 {final['p50']:.1f} ms  (G3 gate: ≤480 ms → "
              f"{'PASS' if final['p50'] <= 480 else 'FAIL'})")
        print(f"  final p50 incl. hangover {final['p50_inclusive']:.1f} ms")
        print(f"  final stage means: ASR {final['asr']:.1f}  LLM {final['llm']:.1f}  "
              f"TTS {final['tts']:.1f}")

    # Behaviour cells, if present.
    cells = sorted(d.glob("behaviour_*.json"))
    if cells:
        print("\n── G7 behaviour cells ──────────────────────────────────────")
        print(f"{'cell':<16}{'emoji%':>8}{'md%':>7}{'degen%':>8}{'words':>7}{'clean%':>8}")
        for c in cells:
            s = json.loads(c.read_text())["summary"]
            print(f"{s['label']:<16}{s['emoji_pct']:>8}{s['markdown_pct']:>7}"
                  f"{s['degenerate_pct']:>8}{s['mean_words']:>7}{s['clean_pct']:>8}")

    v = d / "vram.csv"
    if v.exists():
        vals = []
        for line in v.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            for p in parts:
                if p.endswith("MiB"):
                    vals.append(int(p.split()[0]))
                    break
        if vals:
            print(f"\n  peak VRAM during rows: {max(vals)} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
