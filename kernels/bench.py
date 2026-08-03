#!/usr/bin/env python
"""Microbenchmark: fused 4-bit dequant+GEMV vs the framework op.

Protocol per §7 / §6.5: warm up, then >= 100 timed iterations, report median and
p95, for every implementation on identical inputs. CUDA events are used rather
than wall clock so the measurement is not polluted by launch-queue latency, and
`torch.cuda.synchronize()` bounds each region.

Reports, per shape:
  * unfused PyTorch (dequantize to a full matrix, then `mv`) — the baseline
  * Triton fused
  * CUDA C++ fused
  * achieved bandwidth vs the device peak, since this op is bandwidth-bound and
    "% of peak achieved" is the only honest way to say whether a kernel is good
  * the traffic-model ceiling from kernels/reference.py, so a speedup that
    exceeds physics gets flagged instead of celebrated

Run:  python kernels/bench.py --shapes 4096x4096 --iters 200
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "kernels"))
sys.path.insert(0, str(REPO / "kernels" / "triton"))

from reference import make_quantized_weights, memory_traffic_bytes  # noqa: E402

OUT = REPO / "bench" / "raw"
OUT.mkdir(parents=True, exist_ok=True)


def time_cuda(fn, iters: int, warmup: int) -> dict:
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))    # milliseconds
    times.sort()
    return {
        "median_ms": round(statistics.median(times), 6),
        "p95_ms": round(times[int(len(times) * 0.95) - 1], 6),
        "min_ms": round(times[0], 6),
        "iters": iters,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["4096x4096", "2048x2048", "11008x4096"],
                    help="NxK, matching real decode projections")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=25)
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print("torch not installed"); return 1
    if not torch.cuda.is_available():
        print("=" * 72)
        print("No CUDA device. This benchmark cannot run here.")
        print("See BLOCKED.md BLOCK-1 — the kernels are written and their")
        print("semantics are verified by kernels/tests (Tier 1, 13 tests), but")
        print("no wall-clock number can be produced without an NVIDIA GPU.")
        print("RESULTS.md reports this as a gap, not as an estimate.")
        print("=" * 72)
        return 2

    from dequant_gemv import dequant_gemv_triton, dequant_gemv_unfused
    import build_cuda

    dev = torch.cuda.get_device_properties(0)
    peak_bw = dev.memory_clock_rate * 1000 * (dev.memory_bus_width / 8) * 2 / 1e9 \
        if hasattr(dev, "memory_clock_rate") else None

    try:
        cuda_mod = build_cuda.load_extension()
    except Exception as e:
        print(f"CUDA extension build failed: {e}")
        cuda_mod = None

    results = {"device": dev.name, "peak_bw_gbs": peak_bw, "shapes": {}}

    for shape in args.shapes:
        n, k = (int(v) for v in shape.lower().split("x"))
        g = args.group_size
        d = make_quantized_weights(n, k, g, seed=41)
        rng = np.random.default_rng(43)
        x = rng.standard_normal(k).astype(np.float32)

        packed = torch.from_numpy(d["packed"].astype(np.int32)).cuda()
        scales = torch.from_numpy(d["scales"]).cuda()
        zeros = torch.from_numpy(d["zeros"]).cuda()
        xt = torch.from_numpy(x).cuda()

        traffic = memory_traffic_bytes(n, k, g)
        entry = {"n": n, "k": k, "group_size": g, "traffic": traffic, "impls": {}}

        entry["impls"]["pytorch_unfused"] = time_cuda(
            lambda: dequant_gemv_unfused(packed, scales, zeros, xt, g),
            args.iters, args.warmup)
        entry["impls"]["triton_fused"] = time_cuda(
            lambda: dequant_gemv_triton(packed, scales, zeros, xt, group_size=g),
            args.iters, args.warmup)
        if cuda_mod is not None:
            entry["impls"]["cuda_fused"] = time_cuda(
                lambda: cuda_mod.dequant_gemv(packed, scales, zeros, xt, g),
                args.iters, args.warmup)

        base = entry["impls"]["pytorch_unfused"]["median_ms"]
        for name, m in entry["impls"].items():
            m["speedup_vs_unfused"] = round(base / m["median_ms"], 3)
            # Each implementation moves a DIFFERENT number of bytes, so the
            # achieved-bandwidth figure has to use its own traffic. The first
            # version used fused_bytes for every row, which made the unfused
            # row's GB/s meaningless (it read ~9 GB/s against a 1008 GB/s part,
            # which should have been the tell).
            bytes_moved = (traffic["torch_unfused_bytes"]
                           if name == "pytorch_unfused" else traffic["fused_bytes"])
            m["bytes_moved"] = bytes_moved
            m["achieved_gbs"] = round(bytes_moved / (m["median_ms"] / 1000) / 1e9, 1)
        entry["ceiling_from_traffic_model"] = traffic["ratio"]
        entry["ceiling_vs_torch_baseline"] = traffic["ratio_vs_torch"]
        results["shapes"][shape] = entry

        print(f"\n{'='*78}\n{shape}  (group_size={g})\n{'='*78}")
        print(f"{'impl':<20}{'median ms':>12}{'p95 ms':>11}{'speedup':>10}{'GB/s':>10}")
        print("-" * 78)
        for name, m in entry["impls"].items():
            print(f"{name:<20}{m['median_ms']:>12.5f}{m['p95_ms']:>11.5f}"
                  f"{m['speedup_vs_unfused']:>10.2f}x{m['achieved_gbs']:>10.1f}")
        print(f"\n  traffic-model ceiling: {traffic['ratio']}x  "
              f"(unfused {traffic['unfused_bytes']/1e6:.1f} MB -> "
              f"fused {traffic['fused_bytes']/1e6:.1f} MB)")
        print(f"  ceiling vs the PyTorch baseline as written: "
              f"{traffic['ratio_vs_torch']}x  "
              f"({traffic['torch_unfused_bytes']/1e6:.1f} MB -> "
              f"{traffic['fused_bytes']/1e6:.1f} MB)")
        for name, m in entry["impls"].items():
            if m["speedup_vs_unfused"] > traffic["ratio_vs_torch"] * 1.15:
                print(f"  !! {name} reports {m['speedup_vs_unfused']}x, above even "
                      f"the {traffic['ratio_vs_torch']}x ceiling for the baseline as "
                      f"written — check the benchmark before believing it.")

    (OUT / "kernel_microbench.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {(OUT/'kernel_microbench.json').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
