#!/usr/bin/env python
"""Reference semantics for the fused 4-bit dequantize + GEMV kernel.

This file is the single source of truth that the CUDA C++ and the OpenAI-Triton
implementations are both tested against. It defines:

  * the packed 4-bit weight layout,
  * the group-wise scale/zero-point dequantisation rule,
  * a dead-simple, obviously-correct dequant-then-matmul reference,
  * a NumPy *model of the kernel's own indexing*, so the address arithmetic can
    be verified without a GPU present.

# Why this op

§6 lists four candidate hotspots. Two were eliminated by measurement rather than
by opinion:

  * **log-Mel ASR frontend** — measured at **0.5-0.8 % of ASR time** (4.9 ms of
    ~580 ms, `bench/raw/asr_bakeoff.json`). A kernel there is capped below 1 %
    end-to-end however good it is. Rejected on data.
  * **TTS vocoder head** — Kokoro runs at RTF 0.341 and is a real cost, but the
    clause-streaming design (D-013) already hides all of it except the first
    clause, so the reachable win is small.

That leaves single-stream 4-bit **decode**, which the serving sweep confirms is
the binding constraint: `bench/raw/llamacpp_serving_sweep.json` shows decode at
11.85 tok/s on Metal versus 12.77 tok/s on CPU — **the GPU buys nothing**,
because at batch size 1 the op is entirely memory-bandwidth-bound. Every decode
step streams the whole weight matrix and does one multiply-accumulate per weight.
The arithmetic intensity is ~2 FLOP/byte; there is no compute to accelerate,
only bytes to avoid moving.

That is exactly what fusing fixes. The naive path is:

    W4 --dequantize--> W_fp16 (materialised in HBM) --GEMV--> y

which writes an entire N x K fp16 matrix to memory and immediately reads it back.
The fused kernel dequantises **in registers** and never materialises W_fp16, so
it moves ~N*K/2 bytes instead of ~N*K/2 + 2*N*K + 2*N*K. On paper that is a ~5x
reduction in traffic for the dominant term, which for a bandwidth-bound op is
the whole ballgame.

# Layout

Weights are `[N, K]` int4, packed 8-per-uint32 along K, little-endian nibble
order (element k lands in nibble `k % 8`, i.e. bits `4*(k%8) .. 4*(k%8)+3`).
Scales and zero-points are per `(row, group)` with `group = k // G`.

    w_fp[n, k] = (q[n, k] - zero[n, k // G]) * scale[n, k // G]

Zero-points are stored as int4 too, matching AWQ/GPTQ conventions, so the
dequantised value is exact for any 4-bit q.
"""
from __future__ import annotations

import numpy as np

PACK_FACTOR = 8      # int4 values per uint32
NIBBLE_MASK = 0xF


def pack_int4(q: np.ndarray) -> np.ndarray:
    """Pack `[N, K]` uint8 values in 0..15 into `[N, K//8]` uint32.

    Nibble j of the output word holds element `k = 8*word + j`.
    """
    n, k = q.shape
    assert k % PACK_FACTOR == 0, f"K={k} must be divisible by {PACK_FACTOR}"
    assert q.min() >= 0 and q.max() <= 15, "values must fit in 4 bits"
    q = q.astype(np.uint32).reshape(n, k // PACK_FACTOR, PACK_FACTOR)
    shifts = (4 * np.arange(PACK_FACTOR)).astype(np.uint32)
    return (q << shifts).sum(axis=2, dtype=np.uint32)


def unpack_int4(packed: np.ndarray, k: int) -> np.ndarray:
    """Inverse of :func:`pack_int4`."""
    n = packed.shape[0]
    shifts = (4 * np.arange(PACK_FACTOR)).astype(np.uint32)
    out = (packed[:, :, None] >> shifts) & NIBBLE_MASK
    return out.reshape(n, -1)[:, :k].astype(np.uint8)


def make_quantized_weights(n: int, k: int, group_size: int, seed: int = 0):
    """Build a random but *realistic* quantized weight set.

    Scales are drawn small and positive as they are in a real quantized model;
    zero-points are integers in 0..15. Returns everything needed by both the
    reference and the kernels.
    """
    rng = np.random.default_rng(seed)
    assert k % group_size == 0, "K must be divisible by group_size"
    n_groups = k // group_size

    q = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    scales = (rng.random((n, n_groups)).astype(np.float32) * 0.02 + 0.002)
    zeros = rng.integers(0, 16, size=(n, n_groups)).astype(np.uint8)
    packed = pack_int4(q)
    return {
        "q": q, "packed": packed, "scales": scales, "zeros": zeros,
        "n": n, "k": k, "group_size": group_size, "n_groups": n_groups,
    }


def dequantize_reference(packed, scales, zeros, k: int, group_size: int) -> np.ndarray:
    """Materialise the fp32 weight matrix. Deliberately the slow, obvious way."""
    q = unpack_int4(packed, k).astype(np.float32)
    n = q.shape[0]
    gidx = np.arange(k) // group_size
    z = zeros.astype(np.float32)[:, gidx]          # [N, K]
    s = scales.astype(np.float32)[:, gidx]         # [N, K]
    return (q - z) * s


def gemv_reference(packed, scales, zeros, x, k: int, group_size: int) -> np.ndarray:
    """The unfused baseline: dequantize to a full matrix, then matrix-vector.

    This is what the framework does, and what the fused kernel must match
    numerically and beat in wall-clock.
    """
    w = dequantize_reference(packed, scales, zeros, k, group_size)
    return w @ x.astype(np.float32)


def gemv_kernel_model(packed, scales, zeros, x, k: int, group_size: int,
                      threads_per_row: int = 32) -> np.ndarray:
    """NumPy model of the *fused kernel's own* execution, index for index.

    This exists so the part of a CUDA kernel that is actually hard — the address
    arithmetic, the nibble extraction order, the group indexing, and the
    strided-partial-sum reduction across a warp — can be verified on a machine
    with no GPU. The CUDA and Triton kernels are transliterations of this loop
    nest, so a bug here is a bug there.

    It mirrors the real launch geometry: one warp per output row, each lane
    striding over the K dimension by `threads_per_row` packed words, then a
    tree reduction across lanes.
    """
    n = packed.shape[0]
    n_words = k // PACK_FACTOR
    y = np.zeros(n, dtype=np.float32)

    for row in range(n):                                   # blockIdx.x
        lane_partials = np.zeros(threads_per_row, dtype=np.float32)
        for lane in range(threads_per_row):                # threadIdx.x
            acc = np.float32(0.0)
            # Grid-stride over packed words, exactly as the kernel does.
            for word in range(lane, n_words, threads_per_row):
                packed_word = int(packed[row, word])
                base_k = word * PACK_FACTOR
                for j in range(PACK_FACTOR):
                    q = (packed_word >> (4 * j)) & NIBBLE_MASK
                    kk = base_k + j
                    g = kk // group_size
                    w = (np.float32(q) - np.float32(zeros[row, g])) * np.float32(scales[row, g])
                    acc += w * np.float32(x[kk])
            lane_partials[lane] = acc
        # Warp tree reduction: __shfl_down_sync(mask, v, offset) for
        # offset = 16, 8, 4, 2, 1.
        red = lane_partials.copy()
        offset = threads_per_row // 2
        while offset >= 1:
            red[:offset] = red[:offset] + red[offset:2 * offset]
            offset //= 2
        y[row] = red[0]
    return y


def memory_traffic_bytes(n: int, k: int, group_size: int) -> dict:
    """Bytes moved by each strategy. This is the argument for fusing, in numbers.

    Three models, because the first version of this function had only one and it
    was wrong in a way that made a correct measurement look like a broken one.

    **`ideal_unfused`** — what an *optimal* unfused implementation would move:
    read the packed weights once, write an fp16 matrix, read it back for the
    GEMV. Ratio vs fused ≈ 8.4x.

    **`torch_unfused`** — what `dequant_gemv_unfused` in the Triton module
    *actually* does, which is a chain of PyTorch elementwise ops, each one
    materialising a full `[N, K]` fp32 intermediate in HBM:

        shift -> mask -> reshape/cast -> gather zeros -> gather scales
        -> subtract -> multiply -> matmul

    That is roughly a dozen `N*K*4`-byte passes, not one. On a 4096x4096 layer
    it is ~940 MB rather than the ideal 76 MB.

    **Why this matters.** The first benchmark run on real hardware measured the
    CUDA kernel at 46x and flagged it as impossible against the 8.4x "ceiling".
    The kernel was fine; the ceiling was computed against an idealised baseline
    nobody had written. Checking the achieved bandwidth settled it: the unfused
    path moves ~940 MB in 1.04 ms ≈ 905 GB/s, which is ~90% of an RTX 4090's
    ~1008 GB/s peak. It was bandwidth-bound all along — just moving 12x more
    bytes than the idealised model assumed.

    The lesson kept in the code: a guard that fires is not automatically a bug in
    the thing being guarded. Here it caught a bad *model*, which is exactly what
    a sanity check is for.
    """
    n_groups = k // group_size
    packed_bytes = n * (k // PACK_FACTOR) * 4      # uint32 per 8 weights
    meta_bytes = n * n_groups * (4 + 1)            # fp32 scale + uint8 zero
    x_bytes = k * 4
    y_bytes = n * 4
    w_fp16_bytes = n * k * 2
    nk4 = n * k * 4                                 # one [N, K] fp32 pass

    fused = packed_bytes + meta_bytes + x_bytes + y_bytes

    ideal_unfused = (packed_bytes + meta_bytes      # read packed weights
                     + w_fp16_bytes                 # write dequantised matrix
                     + w_fp16_bytes + x_bytes       # read it back for the GEMV
                     + y_bytes)

    # Each PyTorch op reads its inputs and writes a fresh [N, K] fp32 tensor.
    # Counted conservatively (r/w pairs) for the op chain in
    # dequant_gemv_unfused().
    torch_unfused = (
        packed_bytes + nk4        # unsqueeze/shift  -> [N, K/8, 8] int32
        + nk4 + nk4               # & 0xF
        + nk4 + nk4               # reshape/slice/cast to f32
        + nk4                     # gather zeros -> [N, K]
        + nk4                     # cast zeros to f32
        + nk4                     # gather scales -> [N, K]
        + 3 * nk4 + nk4           # (q - zeros) * scales
        + nk4 + x_bytes + y_bytes  # matmul reads w and x
    )

    return {
        "fused_bytes": int(fused),
        "ideal_unfused_bytes": int(ideal_unfused),
        "torch_unfused_bytes": int(torch_unfused),
        # Kept under the old name so existing callers/tests still work; it is
        # the ratio against the IDEAL baseline, i.e. the conservative one.
        "unfused_bytes": int(ideal_unfused),
        "ratio": round(ideal_unfused / fused, 3),
        "ratio_vs_torch": round(torch_unfused / fused, 3),
        "packed_bytes": int(packed_bytes),
        "materialised_fp16_bytes": int(w_fp16_bytes),
    }


if __name__ == "__main__":
    N, K, G = 256, 512, 128
    d = make_quantized_weights(N, K, G, seed=1)
    rng = np.random.default_rng(2)
    x = rng.standard_normal(K).astype(np.float32)

    ref = gemv_reference(d["packed"], d["scales"], d["zeros"], x, K, G)
    mod = gemv_kernel_model(d["packed"], d["scales"], d["zeros"], x, K, G)
    err = np.abs(ref - mod).max()
    print(f"reference vs kernel-model max abs err: {err:.3e}")
    print(f"round-trip pack/unpack exact: "
          f"{np.array_equal(unpack_int4(d['packed'], K), d['q'])}")
    t = memory_traffic_bytes(4096, 4096, 128)
    print(f"traffic for a 4096x4096 layer: unfused={t['unfused_bytes']/1e6:.1f} MB "
          f"fused={t['fused_bytes']/1e6:.1f} MB  ratio={t['ratio']}x")
