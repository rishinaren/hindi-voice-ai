# BUDGET — append-only ledger

**Hard cap: $7.00 USD.** Re-plan trigger at $6.00 projected.

Rules from §5 of the brief, restated so they are enforceable:
- Every rental writes its **projected** cost here *before* the instance is created.
- Every start and every stop appends a row.
- The destroy command is written before the create command.
- Every rental script carries a wall-clock watchdog that hard-kills the instance.

## Ledger

| # | Timestamp (UTC) | Provider | Instance | $/hr | Event | Δ$ | Running total |
|---|---|---|---|---|---|---|---|
| 1 | 2026-08-02T21:42Z | — | — | — | Project start. Hardware inventory taken: local Apple M3, no NVIDIA GPU. | $0.00 | **$0.00** |
| 2 | 2026-08-02T21:47Z | — | — | — | No cloud credential present in env (see `BLOCKED.md`). No rental possible; GPU phases deferred. | $0.00 | **$0.00** |
| 3 | 2026-08-02T21:50Z | — | local M3 | $0.00 | Decision: LoRA training moved to local MLX on 4-bit base instead of a rented 4090. Avoids the single largest projected line item. | $0.00 | **$0.00** |

## Running total: **$0.00 / $7.00**

## Projected remaining spend

Only incurred if a credential appears (see `BLOCKED.md` for the breakdown):

| Job | Est. $ |
|---|---|
| vLLM + 4-bit serving benchmark | 0.53 |
| CUDA/Triton kernel dev + µbench | 0.88 |
| Mode-A latency + barge-in harness | 0.35 |
| Contingency (interruption / re-run) | 0.50 |
| **Projected total** | **$2.26** |

Projected total is below the $6.00 re-plan trigger, so no down-scoping of the GPU
plan is needed on cost grounds.

## Notes on why this is so cheap

The expensive line item in the original plan was LoRA training (§5 estimated 2–5
GPU-hours). That was eliminated, not deferred: MLX trains a LoRA against a 4-bit
quantized base directly on the M3's unified memory. This costs $0.00, needs no
credential, and is what makes G2 pass while BLOCK-1 is open. See `DECISIONS.md`
D-004.
