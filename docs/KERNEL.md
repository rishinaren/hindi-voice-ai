# P6 — The custom kernel: how the target was chosen

§6 says *"profile first, then write"* and lists four candidate hotspots. Two of
them were eliminated by measurement rather than by preference, which is the part
of this phase worth reading.

## The candidates, and what the measurements said

| Candidate (§6) | Measured | Verdict |
|---|---|---|
| Streaming log-Mel + normalisation ASR frontend | **4.9 ms of ~580 ms ASR time = 0.5–0.8 %** (`bench/raw/asr_bakeoff.json`) | **Rejected.** Amdahl caps a perfect kernel here at under 1 % end-to-end. |
| TTS vocoder / iSTFT head | Kokoro RTF **0.341** — real cost, but clause-streaming (D-013) already hides all of it except clause 1 | **Rejected.** The reachable win is small and already claimed by a scheduling change that cost nothing. |
| Fused 4-bit dequant + GEMV, single-stream decode | Decode is **11.85 tok/s on Metal vs 12.77 tok/s on CPU** (`bench/raw/llamacpp_serving_sweep.json`) | **Chosen.** See below. |
| Fused VAD feature op | Silero VAD is 2.3 MB and runs on 512-sample frames every 32 ms | **Rejected.** Not a hotspot at any measurable resolution. |

## Why decode, and why fusing is the right lever

The serving sweep produced the decisive number. Moving decode from the CPU to
the Apple GPU changed throughput **by less than noise** — 12.77 → 11.85 tok/s,
nominally *slower* — while **prefill went 6.7× faster** (40.4 → 270.7 tok/s) on
exactly the same hardware, model and flags.

That gap is diagnostic. Prefill is compute-bound, so more ALUs help. Batch-1
decode is **memory-bandwidth-bound**: every step streams the entire weight
matrix and performs one multiply-accumulate per weight, an arithmetic intensity
of roughly 2 FLOP/byte. On Apple's unified memory the CPU and GPU share the same
bandwidth, so there was nothing for the GPU to win.

If the op is bandwidth-bound, the only optimisation that matters is moving fewer
bytes. The unfused path does this:

```
W4 --dequantize--> W_fp16 (materialised in HBM) --GEMV--> y
```

It writes an entire N×K fp16 matrix to memory and immediately reads it back. The
fused kernel dequantises **in registers** and never materialises `W_fp16`.

`kernels/reference.py::memory_traffic_bytes` computes the traffic for a
4096×4096 layer at group size 128:

| path | bytes moved |
|---|---|
| unfused | 76.2 MB |
| fused | 9.1 MB |
| **ratio** | **8.39×** |

**That ratio is the ceiling on the speedup**, and `kernels/bench.py` flags any
measured result above it as a broken benchmark rather than a triumph. A
bandwidth-bound kernel cannot beat the bandwidth it saves.

## What exists

| File | What it is |
|---|---|
| `kernels/reference.py` | Packing format, dequantisation rule, obvious-and-correct reference, traffic model, **and a NumPy model of the kernel's own index arithmetic** |
| `kernels/cuda/dequant_gemv.cu` | Hand-written CUDA C++. One warp per output row, grid-stride over packed words, `__shfl_down_sync` reduction, group size as a template parameter so `k / G` compiles to a shift |
| `kernels/triton/dequant_gemv.py` | OpenAI-Triton implementation of the same op, plus the unfused PyTorch baseline it must beat |
| `kernels/tests/test_dequant_gemv.py` | 13 tests that run **without a GPU**, 10 that need one |
| `kernels/bench.py` | µbenchmark: warm-up, ≥100 iterations, CUDA events, median + p95, achieved GB/s, ceiling check |
| `kernels/build_cuda.py` | JIT build via `torch.utils.cpp_extension`; degrades cleanly with a clear message when `nvcc` is absent |

"Triton" here means the **OpenAI GPU kernel DSL**, not NVIDIA Triton Inference
Server, per §2's clarification.

## Testing a CUDA kernel on a machine with no CUDA

This is the part that made the phase deliverable while BLOCK-1 is open.

Nearly all kernel bugs are *index* bugs: nibble extraction order, the group index
`k / G`, the strided walk over packed words, the reduction tree. None of those
need a GPU to be wrong, and none need a GPU to be caught.

So `reference.py` contains `gemv_kernel_model()` — a NumPy function that executes
**the kernel's own loop nest**, index for index: one simulated warp per output
row, each lane striding over packed words by `warpSize`, then the same
`__shfl_down_sync` tree reduction. The CUDA and Triton kernels are
transliterations of that loop nest, so a bug there is a bug here.

13 tests exercise it, including:
- pack/unpack round-trip exactness across four shapes
- **nibble order pinned explicitly** — if the layout ever changes, both kernels
  are silently wrong *together* and every other test still passes
- group-boundary indexing, with one distinct scale per group so an off-by-one is
  immediately visible
- dequantisation exactness at `q == zero` and `q == 15`
- reduction-tree stability across 8/16/32 lanes
- the traffic-model bound itself, so a physically-impossible speedup fails CI

## What is **not** verified

**Neither compiled kernel has ever executed.** There is no NVIDIA GPU on this
machine (see `BLOCKED.md`), so:

- the CUDA C++ has **not been compiled** — `nvcc` is absent
- the Triton kernel has **not been compiled or run** — Triton is CUDA-only
- **no wall-clock speedup has been measured**, and none is claimed anywhere in
  this repo

`kernels/bench.py` prints an explicit refusal rather than an estimate:

```
No CUDA device. This benchmark cannot run here.
... RESULTS.md reports this as a gap, not as an estimate.
```

What is genuinely verified: the op was chosen by profiling rather than by
guessing, the semantics are correct, the index arithmetic is correct, and the
theoretical ceiling is derived and enforced. What is not verified: that the code
compiles, that it is fast, and that it beats the framework op. G8 is reported
**PARTIAL** for exactly that reason.

## Running it on first GPU contact

```bash
python kernels/build_cuda.py          # compile and report the device
pytest kernels/tests -q               # all 23 tests, including the 10 CUDA ones
python kernels/bench.py --shapes 4096x4096 11008x4096 --iters 200
```
