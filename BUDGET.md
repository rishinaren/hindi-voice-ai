# BUDGET — append-only ledger

**Hard cap: $7.00 USD.** Re-plan trigger at $6.00 projected.

Rules from §5 of the brief, restated so they are enforceable:
- Every rental writes its **projected** cost here *before* the instance is created.
- Every start and every stop appends a row.
- The destroy command is written before the create command.
- Every rental script carries a wall-clock watchdog that hard-kills the instance.

## Running total: **$0.18 / $7.00**

*(Convenience summary — the ledger table at the bottom is the source of truth.)*

## What a deposit does and does not protect

Recorded because the intuition is wrong, and getting it wrong is what shaped
`scripts/gpu/provision.sh`: **a Vast.ai balance is not a spending ceiling.**
Per Vast's own billing page, at $0 balance "your instances stop but aren't
destroyed—and storage charges keep accruing", the balance can go negative, and
Auto Top-Up (enabled by default) recharges the card. The only real protection is
*destroying* the instance — hence the destroy trap installed before the create
call, plus a wall-clock watchdog. Auto Top-Up is also disabled manually.

## Why the projected spend is so low

The expensive line item in the original plan was LoRA training — §5 estimated
2–5 GPU-hours, roughly $0.70–1.75. That was eliminated, not deferred: MLX trains
a LoRA against a 4-bit quantized base directly on the M3's unified memory, for
$0.00 and with no credential. See `DECISIONS.md` D-004.

## Projected remaining spend

| Job | Est. $ |
|---|---|
| Kernel numerics + µbenchmark (G8) | 0.15 |
| vLLM + LoRA serving (G6) | 0.15 |
| Mode-A latency (G3 / G5) | 0.15 |
| Contingency (interruption / re-run) | 0.50 |
| **Projected total** | **$0.95** |

Below the $6.00 re-plan trigger, so no down-scoping is needed on cost grounds.

---

## Ledger

<!-- APPEND-ONLY. scripts/gpu/provision.sh appends rows to the END of this file,
     so this table must remain the last thing in it. Do not add prose below. -->

| # | Timestamp (UTC) | Provider | Instance | $/hr | Event | Δ$ | Running total |
|---|---|---|---|---|---|---|---|
| 1 | 2026-08-02T21:42Z | — | — | — | Project start. Hardware inventory: Apple M3, no NVIDIA GPU. | $0.00 | **$0.00** |
| 2 | 2026-08-02T21:47Z | — | — | — | No cloud credential in env (see `BLOCKED.md`). GPU phases deferred. | $0.00 | **$0.00** |
| 3 | 2026-08-02T21:50Z | — | local M3 | $0.00 | LoRA training moved to local MLX on a 4-bit base rather than a rented 4090. Removes the largest projected line item. | $0.00 | **$0.00** |
| 4 | 2026-08-03T01:54Z | vast.ai | — | — | Credential added by operator; $5.00 credit on account. **Dry-run only** — cheapest qualifying RTX 4090 was $0.2947/hr, CUDA 12.8. No instance created. | $0.00 | **$0.00** |
| 5 | 2026-08-03T01:56:41Z | vast.ai | RTX_4090 (instance 46660828) | $0.2594 | **Aborted run.** SSH failed (no SSH key registered on the account). The script's automatic destroy ALSO failed — `vastai destroy instance` prompts `[y/N]` and aborted on EOF — so the instance was destroyed manually ~2 min later. Both bugs fixed: `-y` flag, and a real SSH-readiness probe. | ~$0.01 | **~$0.01** |
| 6 | 2026-08-03T02:10Z | vast.ai | RTX 4090 (instance 46661518) | $0.2594–0.30/hr | **G8 MEASURED.** ~62 min: kernel numerics 22/22 pass, µbenchmark across 3 shapes. Two hardware-only bugs found and fixed. vLLM (G6) did not finish — `pip install vllm` at runtime is too slow; use a vLLM base image next time. Instance destroyed. | $0.17 | **$0.18** |
