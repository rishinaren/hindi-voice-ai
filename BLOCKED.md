# BLOCKED

Per §4 of the build brief, this file exists only for the three sanctioned halt
conditions. **None is currently live.** BLOCK-1 (the GPU credential) was open
from 2026-08-02 to 2026-08-03 and halted only the GPU-path gates; it is
resolved below, kept for the record.

---

## BLOCK-1 — Missing cloud-GPU credential (§4.1)

**Status:** RESOLVED 2026-08-03 — a `vastai` credential was configured in the
CLI's own config (never read, printed, or logged by any script here, per §3).
Every GPU-path gate has since run real rentals: see the `BUDGET.md` ledger
(12 instances to date, all verified destroyed) and `logs/gpu/`.

### What to set

Set **one** of these environment variables and the GPU phases unblock. In
preference order:

```bash
export VAST_API_KEY="..."     # vast.ai — cheapest interruptible RTX 4090s
```

```bash
export RUNPOD_API_KEY="..."   # RunPod Community Cloud — second choice
```

Neither is currently set. I checked `VAST_API_KEY`, `VASTAI_API_KEY`,
`RUNPOD_API_KEY`, `LAMBDA_API_KEY`, `MODAL_TOKEN_ID`, `HF_TOKEN`,
`HUGGING_FACE_HUB_TOKEN` — all unset. (I only tested for presence; no value was
read, printed, or logged.)

`HF_TOKEN` is **not** required: the model shortlist is deliberately restricted to
non-gated repos (Apache-2.0 / MIT) so that no token is needed for any download.

### Why this blocks

This machine is an Apple M3 (see [`docs/HARDWARE.md`](docs/HARDWARE.md)). It has
no NVIDIA GPU, so:

- **vLLM cannot run.** vLLM requires CUDA or ROCm. There is no macOS/Metal build.
- **CUDA C++ and OpenAI-Triton kernels cannot be compiled or run.** Both target
  NVIDIA PTX. There is no `nvcc` and no CUDA driver on this platform.

No amount of local effort substitutes for the hardware. This is condition §4.1
(missing credential), not §4.3 (physically impossible) — the work is fully
specified and ready to execute the moment a key exists.

### Exactly which gates this holds up

| Gate | Effect of the block | What still happens locally |
|---|---|---|
| G3 — 480 ms p50, Mode A | **Blocked.** Cannot measure a GPU path. | CPU-mode `voice_to_voice_ms` measured in full, reported honestly as a CPU number. |
| G5 — 3.4× speedup | **Partially blocked.** The Mode-A speedup is unmeasurable. | The baseline→optimized speedup **is** measured end-to-end on L1's CPU, same hardware / prompts / session, which is a valid and defensible speedup claim in its own right. |
| G6 — vLLM serving | **Blocked.** | vLLM server config, LoRA-serving args, and request-trace tooling are written and committed, ready to run. |
| G7 — 4-bit quantization | **Half blocked.** GPU-side AWQ/GPTQ unmeasurable. | CPU-side Q4_K_M GGUF is measured in full, including the quality delta vs fp16. |
| G8 — custom kernel | **Blocked for measurement.** | Kernel is written in **both** CUDA C++ and OpenAI Triton, with the pytest numerics harness and the µbenchmark, all committed and runnable on first GPU contact. |

Gates **G1, G2, G4, G9, G10** are unaffected and proceed locally. In particular
**G2 (LoRA) is not blocked** — the adapter is trained locally on the M3 via MLX
on a 4-bit base, which costs $0.00 and needs no rental.

### Cost if unblocked

Projected, from §5's own numbers and re-verified against live rates before any
rental actually happens:

| Job | Instance | Est. hrs | Est. $ |
|---|---|---|---|
| vLLM + 4-bit serving benchmark, ablation rows | RTX 4090 interruptible | 1.5 | ~$0.53 |
| Profile + CUDA/Triton kernel dev, µbench, integration | RTX 4090 interruptible | 2.5 | ~$0.88 |
| Mode-A 100-turn latency + barge-in harness | RTX 4090 interruptible | 1.0 | ~$0.35 |
| **Total** | | **5.0** | **~$1.76** |

Comfortably inside the $7.00 cap, with the LoRA training already done for free
locally. `BUDGET.md` holds the live ledger; `$0.00` has been spent so far.

---

## Resolved blocks

* **BLOCK-1** (missing cloud-GPU credential) — resolved 2026-08-03 when the
  operator stored a vast.ai key in the CLI config. G8 passed the same day on a
  $0.18 rental; the Mode A (G6/G3) campaign followed. Actual GPU spend has run
  far under the $1.76 projection above — the ledger in `BUDGET.md` is the
  source of truth.
