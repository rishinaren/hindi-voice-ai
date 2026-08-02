#!/usr/bin/env python
"""JIT-compile the hand-written CUDA kernel via torch.utils.cpp_extension.

Kept separate from the test file so `pytest` can `importorskip` it cleanly on a
machine with no `nvcc`, rather than failing at import time.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "kernels" / "cuda" / "dequant_gemv.cu"

_CACHED = None


def cuda_available() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "torch not installed"
    if not torch.cuda.is_available():
        return False, "no CUDA device visible (see BLOCKED.md BLOCK-1)"
    from torch.utils.cpp_extension import CUDA_HOME
    if not CUDA_HOME:
        return False, "CUDA_HOME unset / nvcc not found"
    return True, torch.cuda.get_device_name(0)


def load_extension(verbose: bool = False):
    """Compile and return the extension module. Cached per process."""
    global _CACHED
    if _CACHED is not None:
        return _CACHED

    ok, why = cuda_available()
    if not ok:
        raise RuntimeError(f"cannot build CUDA extension: {why}")

    from torch.utils.cpp_extension import load

    _CACHED = load(
        name="dequant_gemv_cuda",
        sources=[str(SRC)],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-DWITH_TORCH",
            # Keep line info so Nsight Compute can attribute stalls to source.
            "-lineinfo",
        ],
        extra_cflags=["-O3", "-DWITH_TORCH"],
        verbose=verbose,
    )
    return _CACHED


if __name__ == "__main__":
    ok, why = cuda_available()
    print(f"CUDA available: {ok} ({why})")
    if ok:
        m = load_extension(verbose=True)
        print("built:", m)
    else:
        print(f"source is present and ready to build: {SRC.relative_to(REPO)}")
        print("run this again on a machine with an NVIDIA GPU.")
