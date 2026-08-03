#!/usr/bin/env python
"""OpenAI-Triton implementation of the fused 4-bit dequantize + GEMV.

Same op, same layout, same semantics as `kernels/cuda/dequant_gemv.cu` — see
`kernels/reference.py` for the contract both must satisfy. §2 of the brief asks
for the hot-path kernel in **both** Triton and hand-written CUDA C++, benchmarked
against each other and against the framework op.

"Triton" here means the **OpenAI GPU kernel DSL**, not NVIDIA Triton Inference
Server.

# How this differs from the CUDA version, and why

The CUDA kernel assigns one *warp* per output row and reduces with
`__shfl_down_sync`. Triton has no warp-level primitives exposed; it works on
tiles, and the compiler chooses the intra-block layout. So this version assigns
one *program* per block of `BLOCK_N` rows and reduces along a `BLOCK_K` tile with
`tl.sum`. That is the idiomatic shape, and it lets the compiler pick vector
widths and scheduling rather than fighting it.

The consequence worth knowing at review time: the two implementations are not
line-for-line ports, so they can differ in floating-point *summation order* and
therefore in the last bits of the result. The numerics test allows a tolerance
that reflects that, instead of demanding exact equality it would be wrong to
expect.

# Unpacking, done branchlessly

Element `k` lives in nibble `k % 8` of word `k // 8`. Rather than an 8-way
unrolled scalar loop, the shift amount is computed as a vector
(`4 * (k % 8)`), so a whole tile of nibbles is extracted with one shift and one
mask.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:  # Triton is CUDA-only; this file must still import on a Mac
    HAVE_TRITON = False

PACK_FACTOR = 8


if HAVE_TRITON:

    @triton.jit
    def _dequant_gemv_kernel(
        packed_ptr, scales_ptr, zeros_ptr, x_ptr, y_ptr,
        N, K, GROUP_SIZE: tl.constexpr,
        stride_packed_n, stride_scales_n, stride_zeros_n,
        # PACK_FACTOR must be a kernel parameter, not the module-level global.
        # Triton's JIT refuses to close over plain Python globals:
        #   NameError: Cannot access global variable PACK_FACTOR from within
        #   @jit'ed function ... only ... annotated as constexpr
        # This compiles fine as ordinary Python and fails only when Triton
        # actually lowers the kernel, so it is invisible to any test that does
        # not have a GPU. It was caught on the first real hardware run.
        PACK_FACTOR: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)      # rows
        row_mask = offs_n < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)               # columns
            k_mask = offs_k < K

            # Locate each k inside the packed representation.
            word_idx = offs_k // PACK_FACTOR
            nibble = offs_k % PACK_FACTOR
            shift = (4 * nibble).to(tl.uint32)

            packed = tl.load(
                packed_ptr + offs_n[:, None] * stride_packed_n + word_idx[None, :],
                mask=row_mask[:, None] & k_mask[None, :], other=0,
            ).to(tl.uint32)

            q = ((packed >> shift[None, :]) & 0xF).to(tl.float32)

            # Group-wise scale / zero-point.
            g = offs_k // GROUP_SIZE
            scale = tl.load(
                scales_ptr + offs_n[:, None] * stride_scales_n + g[None, :],
                mask=row_mask[:, None] & k_mask[None, :], other=0.0,
            )
            zero = tl.load(
                zeros_ptr + offs_n[:, None] * stride_zeros_n + g[None, :],
                mask=row_mask[:, None] & k_mask[None, :], other=0,
            ).to(tl.float32)

            w = (q - zero) * scale
            xv = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0)

            acc += tl.sum(w * xv[None, :], axis=1)

        tl.store(y_ptr + offs_n, acc, mask=row_mask)


def dequant_gemv_triton(
    packed: torch.Tensor,   # [N, K/8] int32
    scales: torch.Tensor,   # [N, K/G] float32
    zeros: torch.Tensor,    # [N, K/G] uint8
    x: torch.Tensor,        # [K]      float32
    group_size: int = 128,
    block_n: int = 32,
    block_k: int = 256,
) -> torch.Tensor:
    """Fused 4-bit dequantize + GEMV. Returns `[N]` float32."""
    if not HAVE_TRITON:
        raise RuntimeError(
            "Triton is not available. It is CUDA-only and this machine has no "
            "NVIDIA GPU — see BLOCKED.md BLOCK-1."
        )
    assert packed.is_cuda and x.is_cuda, "tensors must be on CUDA"
    N = packed.shape[0]
    K = x.shape[0]
    assert packed.shape[1] * PACK_FACTOR == K, "packed/K mismatch"
    assert K % group_size == 0, "K must be divisible by group_size"

    y = torch.empty(N, device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(N, block_n),)
    _dequant_gemv_kernel[grid](
        packed, scales, zeros, x, y,
        N, K, group_size,
        packed.stride(0), scales.stride(0), zeros.stride(0),
        PACK_FACTOR=PACK_FACTOR,
        BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return y


def dequant_gemv_unfused(
    packed: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
    x: torch.Tensor, group_size: int = 128,
) -> torch.Tensor:
    """The framework baseline this kernel has to beat.

    Dequantizes to a full matrix with ordinary PyTorch ops, then calls `mv`.
    This is what a competent person writes first, and it is the honest thing to
    measure against: it materialises an N*K matrix in HBM and reads it straight
    back, which is the traffic the fused kernel exists to avoid.
    """
    N, n_words = packed.shape
    K = x.shape[0]
    shifts = (4 * torch.arange(PACK_FACTOR, device=packed.device, dtype=torch.int32))
    q = (packed.unsqueeze(-1) >> shifts) & 0xF          # [N, K/8, 8]
    q = q.reshape(N, -1)[:, :K].to(torch.float32)

    gidx = torch.arange(K, device=x.device) // group_size
    w = (q - zeros[:, gidx].to(torch.float32)) * scales[:, gidx]
    return w @ x
