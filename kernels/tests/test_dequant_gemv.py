#!/usr/bin/env python
"""Numerics tests for the fused 4-bit dequantize + GEMV kernel.

Two tiers, on purpose:

**Tier 1 — runs anywhere, including on a machine with no GPU.**
Verifies the packing format and the kernel's *own index arithmetic* against the
obvious reference, using the NumPy execution model in `kernels/reference.py`.
This is where nearly all kernel bugs actually live: nibble order, group
indexing, the strided walk over packed words, and the reduction tree. Catching
them without a GPU is most of the value, and it is the only tier that can run
while BLOCK-1 is open.

**Tier 2 — requires CUDA; skipped cleanly otherwise.**
Runs the real CUDA C++ and Triton kernels and compares against the reference and
against each other.

Honesty note: while BLOCK-1 is open only Tier 1 has ever executed. `RESULTS.md`
states exactly that — the semantics are verified, the compiled kernels are not.

Run:  pytest kernels/tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "kernels"))

from reference import (  # noqa: E402
    PACK_FACTOR, dequantize_reference, gemv_kernel_model, gemv_reference,
    make_quantized_weights, memory_traffic_bytes, pack_int4, unpack_int4,
)

SHAPES = [(64, 128, 64), (128, 256, 128), (256, 512, 128), (333, 1024, 128)]


# ---------------------------------------------------------------------------
# Tier 1 — no GPU required
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,k,g", SHAPES)
def test_pack_unpack_roundtrip_is_exact(n, k, g):
    d = make_quantized_weights(n, k, g, seed=n + k)
    assert np.array_equal(unpack_int4(d["packed"], k), d["q"])


def test_nibble_order_is_little_endian_within_the_word():
    # Pins the layout the CUDA and Triton kernels both assume. If this ever
    # changes, both kernels are silently wrong and every other test still
    # passes, because they'd be consistently wrong together.
    q = np.arange(PACK_FACTOR, dtype=np.uint8).reshape(1, PACK_FACTOR)
    word = int(pack_int4(q)[0, 0])
    for j in range(PACK_FACTOR):
        assert (word >> (4 * j)) & 0xF == j, f"element {j} not in nibble {j}"


@pytest.mark.parametrize("n,k,g", SHAPES)
def test_kernel_index_model_matches_reference(n, k, g):
    """The important one: the kernel's addressing produces the reference answer.

    `gemv_kernel_model` walks packed words with a lane stride and reduces across
    a simulated warp, exactly as the CUDA kernel does. Agreement here means the
    address arithmetic is right.
    """
    d = make_quantized_weights(n, k, g, seed=7)
    rng = np.random.default_rng(11)
    x = rng.standard_normal(k).astype(np.float32)

    ref = gemv_reference(d["packed"], d["scales"], d["zeros"], x, k, g)
    got = gemv_kernel_model(d["packed"], d["scales"], d["zeros"], x, k, g)

    denom = np.maximum(np.abs(ref), 1e-6)
    assert np.max(np.abs(ref - got) / denom) < 1e-4


def test_dequantisation_rule_is_exact_at_the_extremes():
    # q == zero must give exactly 0.0, and the span must be exactly 15 scales.
    # Off-by-one errors in the zero-point convention hide everywhere else.
    n, k, g = 4, 64, 64
    q = np.full((n, k), 7, dtype=np.uint8)
    packed = pack_int4(q)
    scales = np.full((n, k // g), 0.01, dtype=np.float32)
    zeros = np.full((n, k // g), 7, dtype=np.uint8)
    w = dequantize_reference(packed, scales, zeros, k, g)
    assert np.allclose(w, 0.0, atol=0), "q == zero must dequantize to exactly zero"

    q_hi = np.full((n, k), 15, dtype=np.uint8)
    zeros0 = np.zeros((n, k // g), dtype=np.uint8)
    w_hi = dequantize_reference(pack_int4(q_hi), scales, zeros0, k, g)
    assert np.allclose(w_hi, 15 * 0.01, rtol=1e-6)


def test_group_boundaries_use_the_right_scale():
    """Every group gets a distinct scale; a k/G indexing bug shows up here.

    With one group per 8 weights and scale == group index, the dequantised value
    at position k must be (q - 0) * (k // g). Any off-by-one in the group index
    is immediately visible.
    """
    n, k, g = 2, 64, 8
    q = np.ones((n, k), dtype=np.uint8)
    scales = np.tile(np.arange(1, k // g + 1, dtype=np.float32), (n, 1))
    zeros = np.zeros((n, k // g), dtype=np.uint8)
    w = dequantize_reference(pack_int4(q), scales, zeros, k, g)
    expected = np.tile(np.repeat(np.arange(1, k // g + 1), g), (n, 1)).astype(np.float32)
    assert np.allclose(w, expected)


def test_warp_reduction_ordering_is_stable_across_lane_counts():
    # The reduction tree must give the same answer for any power-of-two lane
    # count, up to float associativity.
    d = make_quantized_weights(32, 256, 128, seed=3)
    rng = np.random.default_rng(5)
    x = rng.standard_normal(256).astype(np.float32)
    ref = gemv_reference(d["packed"], d["scales"], d["zeros"], x, 256, 128)
    for lanes in (8, 16, 32):
        got = gemv_kernel_model(d["packed"], d["scales"], d["zeros"], x, 256, 128,
                                threads_per_row=lanes)
        denom = np.maximum(np.abs(ref), 1e-6)
        assert np.max(np.abs(ref - got) / denom) < 1e-4, f"lanes={lanes}"


def test_traffic_model_bounds_any_claimed_speedup():
    # A bandwidth-bound op cannot exceed the traffic ratio. This test encodes
    # the sanity check so a bogus benchmark result gets caught by CI rather than
    # by an interviewer.
    t = memory_traffic_bytes(4096, 4096, 128)
    assert t["fused_bytes"] < t["unfused_bytes"]
    assert 5.0 < t["ratio"] < 12.0, f"unexpected traffic ratio {t['ratio']}"


# ---------------------------------------------------------------------------
# Tier 2 — requires CUDA
# ---------------------------------------------------------------------------

def _torch_or_skip():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device (see BLOCKED.md BLOCK-1)")
    return torch


@pytest.mark.parametrize("n,k,g", SHAPES)
def test_triton_matches_reference(n, k, g):
    torch = _torch_or_skip()
    sys.path.insert(0, str(REPO / "kernels" / "triton"))
    from dequant_gemv import dequant_gemv_triton  # noqa: E402

    d = make_quantized_weights(n, k, g, seed=13)
    rng = np.random.default_rng(17)
    x = rng.standard_normal(k).astype(np.float32)
    ref = gemv_reference(d["packed"], d["scales"], d["zeros"], x, k, g)

    got = dequant_gemv_triton(
        torch.from_numpy(d["packed"].astype(np.int32)).cuda(),
        torch.from_numpy(d["scales"]).cuda(),
        torch.from_numpy(d["zeros"]).cuda(),
        torch.from_numpy(x).cuda(),
        group_size=g,
    ).cpu().numpy()

    denom = np.maximum(np.abs(ref), 1e-5)
    # 2e-3 rather than 1e-6: Triton reduces over a tile while the reference
    # accumulates sequentially, so summation order differs. Demanding bitwise
    # equality of two different reduction orders would be wrong, not strict.
    assert np.max(np.abs(ref - got) / denom) < 2e-3


@pytest.mark.parametrize("n,k,g", SHAPES)
def test_cuda_matches_reference(n, k, g):
    torch = _torch_or_skip()
    build = pytest.importorskip("build_cuda", reason="kernels/build_cuda.py")
    mod = build.load_extension()

    d = make_quantized_weights(n, k, g, seed=19)
    rng = np.random.default_rng(23)
    x = rng.standard_normal(k).astype(np.float32)
    ref = gemv_reference(d["packed"], d["scales"], d["zeros"], x, k, g)

    got = mod.dequant_gemv(
        torch.from_numpy(d["packed"].astype(np.int32)).cuda(),
        torch.from_numpy(d["scales"]).cuda(),
        torch.from_numpy(d["zeros"]).cuda(),
        torch.from_numpy(x).cuda(),
        g,
    ).cpu().numpy()

    denom = np.maximum(np.abs(ref), 1e-5)
    assert np.max(np.abs(ref - got) / denom) < 2e-3


def test_cuda_and_triton_agree_with_each_other():
    torch = _torch_or_skip()
    sys.path.insert(0, str(REPO / "kernels" / "triton"))
    from dequant_gemv import dequant_gemv_triton  # noqa: E402
    build = pytest.importorskip("build_cuda")
    mod = build.load_extension()

    n, k, g = 512, 2048, 128
    d = make_quantized_weights(n, k, g, seed=29)
    rng = np.random.default_rng(31)
    x = rng.standard_normal(k).astype(np.float32)
    args = (
        torch.from_numpy(d["packed"].astype(np.int32)).cuda(),
        torch.from_numpy(d["scales"]).cuda(),
        torch.from_numpy(d["zeros"]).cuda(),
        torch.from_numpy(x).cuda(),
    )
    a = mod.dequant_gemv(*args, g).cpu().numpy()
    b = dequant_gemv_triton(*args, group_size=g).cpu().numpy()
    denom = np.maximum(np.abs(a), 1e-5)
    assert np.max(np.abs(a - b) / denom) < 2e-3


def test_real_audio_derived_activations_do_not_break_numerics():
    """§6 asks for correctness over randomized inputs *and* real audio.

    Activation vectors from real speech are not Gaussian — they are sparse-ish
    and heavy-tailed after a few layers, which is exactly the distribution that
    exposes accumulation-order problems that random normals hide.
    """
    torch = _torch_or_skip()
    sys.path.insert(0, str(REPO / "kernels" / "triton"))
    from dequant_gemv import dequant_gemv_triton  # noqa: E402

    sys.path.insert(0, str(REPO / "python"))
    from asr.mel import log_mel  # noqa: E402
    import soundfile as sf

    wavs = sorted((REPO / "data" / "fleurs_hi" / "audio").rglob("*.wav"))
    if not wavs:
        pytest.skip("FLEURS audio not fetched; run scripts/fetch_fleurs_hi.py")

    audio, _ = sf.read(wavs[0], dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(1)
    feats = log_mel(audio).reshape(-1)

    k, g, n = 2048, 128, 256
    x = np.resize(feats, k).astype(np.float32)
    d = make_quantized_weights(n, k, g, seed=37)
    ref = gemv_reference(d["packed"], d["scales"], d["zeros"], x, k, g)
    got = dequant_gemv_triton(
        torch.from_numpy(d["packed"].astype(np.int32)).cuda(),
        torch.from_numpy(d["scales"]).cuda(),
        torch.from_numpy(d["zeros"]).cuda(),
        torch.from_numpy(x).cuda(),
        group_size=g,
    ).cpu().numpy()
    denom = np.maximum(np.abs(ref), 1e-5)
    assert np.max(np.abs(ref - got) / denom) < 2e-3
