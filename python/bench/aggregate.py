#!/usr/bin/env python
"""Aggregate latency JSONL into the §7 ablation table, histogram and plot.

Reads the per-turn records the Rust orchestrator writes (one JSON object per
line, schema in `rust/orchestrator/src/metrics.rs`) and produces:

  * the ablation table: p50 per configuration, delta vs previous, cumulative
    speedup
  * `demo/latency_histogram.png`
  * `demo/ablation.png`

Rules enforced here rather than assumed:
  * Incomplete turns and barge-in turns never enter a percentile — the Rust
    side marks them and this side drops them, so a cancelled turn cannot
    flatter or spoil a distribution.
  * Percentiles are nearest-rank, so every reported value is a measurement that
    actually happened rather than an interpolation between two.
  * `end_of_speech_inclusive_ms` is reported alongside `voice_to_voice_ms`
    every time. §7: "Never report only the flattering one."

Usage:
  python python/bench/aggregate.py --results bench/results
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Order matters: each row's delta is measured against the row above it.
ABLATION_ORDER = [
    ("baseline",     "Baseline (whole-utterance ASR, no clause TTS, no cache)"),
    ("promptcache",  "+ prompt-prefix KV cache"),
    ("streamasr",    "+ streaming ASR partials"),
    ("clausetts",    "+ clause-level TTS streaming"),
]


def percentile(sorted_vals: list[float], p: float):
    """Nearest-rank. Every returned value is one that was actually measured."""
    if not sorted_vals:
        return None
    rank = max(math.ceil(p / 100.0 * len(sorted_vals)), 1)
    return sorted_vals[min(rank, len(sorted_vals)) - 1]


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def summarize(records: list[dict]) -> dict:
    n_barge = sum(1 for r in records if r.get("barged_in"))
    usable = [r for r in records if r.get("complete") and not r.get("barged_in")]
    v2v = sorted(r["voice_to_voice_ms"] for r in usable
                 if r.get("voice_to_voice_ms") is not None)
    incl = sorted(r["end_of_speech_inclusive_ms"] for r in usable
                  if r.get("end_of_speech_inclusive_ms") is not None)

    def stage_mean(key):
        vals = [r[key] for r in usable if r.get(key) is not None]
        return round(sum(vals) / len(vals), 1) if vals else None

    return {
        "n": len(v2v),
        "n_total": len(records),
        "n_excluded_bargein": n_barge,
        "n_excluded_incomplete": len(records) - len(usable) - n_barge,
        "p50": percentile(v2v, 50), "p90": percentile(v2v, 90),
        "p95": percentile(v2v, 95), "p99": percentile(v2v, 99),
        "mean": round(sum(v2v) / len(v2v), 1) if v2v else None,
        "min": v2v[0] if v2v else None, "max": v2v[-1] if v2v else None,
        "p50_inclusive": percentile(incl, 50),
        "stage_asr_ms": stage_mean("stage_asr_ms"),
        "stage_llm_ms": stage_mean("stage_llm_ms"),
        "stage_tts_ms": stage_mean("stage_tts_ms"),
        "stage_playout_ms": stage_mean("stage_playout_ms"),
        "vad_hangover_ms": usable[0].get("vad_hangover_ms") if usable else None,
    }


def plot(summaries: dict, all_records: dict, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed — skipping plots)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # --- histogram of the optimised configuration -------------------------
    best = None
    for key, _ in reversed(ABLATION_ORDER):
        if summaries.get(key, {}).get("n"):
            best = key
            break
    if best:
        vals = [r["voice_to_voice_ms"] for r in all_records[best]
                if r.get("complete") and not r.get("barged_in")
                and r.get("voice_to_voice_ms") is not None]
        s = summaries[best]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(vals, bins=30, color="#3b7dd8", edgecolor="white", alpha=0.9)
        for p, c, ls in [("p50", "#e2574c", "-"), ("p95", "#f0a202", "--")]:
            if s[p] is not None:
                ax.axvline(s[p], color=c, linestyle=ls, linewidth=2,
                           label=f"{p} = {s[p]:.0f} ms")
        ax.set_xlabel("voice_to_voice_ms  (VAD endpoint → first reply sample to the device)")
        ax.set_ylabel("turns")
        ax.set_title(f"Voice-to-voice latency — {best}, n={s['n']}  (Apple M3, CPU only)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "latency_histogram.png", dpi=140)
        plt.close(fig)
        print(f"  wrote {(out_dir/'latency_histogram.png').relative_to(REPO)}")

    # --- ablation bar chart ----------------------------------------------
    rows = [(lbl, summaries[k]["p50"]) for k, lbl in ABLATION_ORDER
            if summaries.get(k, {}).get("p50") is not None]
    if len(rows) >= 2:
        fig, ax = plt.subplots(figsize=(10, 5))
        labels = [r[0].replace("+ ", "+\n") for r in rows]
        vals = [r[1] for r in rows]
        bars = ax.bar(labels, vals, color="#3b7dd8", edgecolor="white")
        bars[-1].set_color("#2a9d5c")
        base = vals[0]
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v,
                    f"{v:.0f} ms\n{base/v:.2f}×", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("voice_to_voice_ms  (p50)")
        ax.set_title("Ablation: cumulative effect of each optimisation (Apple M3, CPU only)")
        ax.margins(y=0.18)
        fig.tight_layout()
        fig.savefig(out_dir / "ablation.png", dpi=140)
        plt.close(fig)
        print(f"  wrote {(out_dir/'ablation.png').relative_to(REPO)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "bench" / "results"))
    ap.add_argument("--out", default=str(REPO / "bench" / "results" / "ablation.json"))
    ap.add_argument("--plots", default=str(REPO / "demo"))
    args = ap.parse_args()

    res_dir = Path(args.results)
    summaries, all_records = {}, {}
    for key, _ in ABLATION_ORDER:
        recs = load(res_dir / f"latency_{key}.jsonl")
        all_records[key] = recs
        if recs:
            summaries[key] = summarize(recs)

    if not summaries:
        print(f"no latency_*.jsonl under {res_dir} — run scripts/run_bench.sh first")
        return 1

    print(f"\n{'='*104}")
    print("ABLATION — voice_to_voice_ms, Apple M3 (8 cores, 16 GiB), CPU only, "
          "Qwen3.5-2B Q4_K_M")
    print(f"{'='*104}")
    print(f"{'configuration':<52}{'n':>5}{'p50 ms':>10}{'Δ prev':>10}"
          f"{'cumulative':>12}{'p95 ms':>10}")
    print("-" * 104)

    prev = None
    first = None
    table = []
    for key, label in ABLATION_ORDER:
        s = summaries.get(key)
        if not s or s["p50"] is None:
            print(f"{label:<52}{'—':>5}{'not measured':>10}")
            continue
        if first is None:
            first = s["p50"]
        delta = f"{(prev - s['p50'])/prev*100:+.0f}%" if prev else "—"
        cum = f"{first / s['p50']:.2f}×"
        print(f"{label:<52}{s['n']:>5}{s['p50']:>10.1f}{delta:>10}{cum:>12}"
              f"{s['p95']:>10.1f}")
        table.append({"key": key, "label": label, **s,
                      "delta_vs_prev_pct": delta, "cumulative_speedup": cum})
        prev = s["p50"]

    print("-" * 104)
    if table:
        b, o = table[0], table[-1]
        print(f"\n  SPEEDUP (baseline p50 / optimised p50): "
              f"{b['p50']:.1f} / {o['p50']:.1f} = **{b['p50']/o['p50']:.2f}×**")
        print(f"\n  Stage breakdown of the optimised configuration (means, ms):")
        print(f"    ASR            {o['stage_asr_ms']}")
        print(f"    LLM→1st token  {o['stage_llm_ms']}")
        print(f"    TTS 1st chunk  {o['stage_tts_ms']}")
        print(f"    playout        {o['stage_playout_ms']}")
        print(f"\n  voice_to_voice_ms p50           : {o['p50']:.1f} ms")
        print(f"  end_of_speech_inclusive_ms p50  : {o['p50_inclusive']:.1f} ms  "
              f"(+{o['vad_hangover_ms']:.0f} ms VAD hangover the user sat through)")
        print(f"  excluded: {o['n_excluded_incomplete']} incomplete, "
              f"{o['n_excluded_bargein']} barge-in")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"ablation": table, "summaries": summaries}, indent=2))
    print(f"\n  wrote {Path(args.out).relative_to(REPO)}")
    plot(summaries, all_records, Path(args.plots))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
