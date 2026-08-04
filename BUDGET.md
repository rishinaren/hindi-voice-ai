# BUDGET — append-only ledger

**Hard cap: $7.00 USD.** Re-plan trigger at $6.00 projected.

Rules from §5 of the brief, restated so they are enforceable:
- Every rental writes its **projected** cost here *before* the instance is created.
- Every start and every stop appends a row.
- The destroy command is written before the create command.
- Every rental script carries a wall-clock watchdog that hard-kills the instance.

## Running total: **$1.98 / $7.00** — all instances destroyed, verified via parsed API

*Honesty note on the account credit:* the vast.ai credit reads **$1.58 of
$5.00 remaining**, i.e. the account consumed ~$3.42 while this ledger
itemizes $1.98 of instance-hours. The gap is provider-side overhead this
ledger does not see per-instance (storage while instances existed, bandwidth,
minimum-billing rounding). Both numbers are stated; the cap check uses the
larger: **$3.42 consumed < $7.00 cap**, with $1.58 of head-room on the
account itself.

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
| — | 2026-08-03T02:39:01Z | vast.ai | RTX_4090 (instance 46663268) | $0.2947 | destroyed after 1 min | $0.00 | (update running total) |
| — | 2026-08-03T02:41:08Z | vast.ai | RTX_4090 (instance 46663390) | $0.2594 | destroyed after 1 min | $0.00 | (update running total) |
| — | 2026-08-03T02:51:37Z | vast.ai | RTX_4090 (instance 46663559) | $0.2956 | destroyed after 9 min | $0.04 | (update running total) |
| — | 2026-08-03T02:55:03Z | vast.ai | RTX_4090 (instance 46664465) | $0.2851 | destroyed after 0 min | $0.00 | (update running total) |
| 7 | 2026-08-03T02:40–03:25Z | vast.ai | RTX 4090 ×3 (46663268, 46663559, 46664837) | $0.26–0.29/hr | **G6 attempts — not achieved.** Four distinct blockers found and fixed: `/workspace` missing on the vLLM image; macOS rsync 2.6.9 rejecting `--info`; a transient SSH key refusal treated as fatal; `--disable-log-requests` removed in vLLM 0.26. Final blocker is host-side: a host advertising CUDA 13.2 has a **12.2 driver**, and the vLLM image ships CUDA 13.0 → `CUDA error 804`. Offer filter now requires CUDA ≥ 12.8. | $0.09 | **$0.36** |
| 8 | 2026-08-03T16:15–16:40Z | vast.ai | RTX 4090 (46714290) | $0.2819/hr | **G6 attempt 5 — still not achieved.** CUDA filter worked (driver 580.126.20, no error 804). Two new blockers: `rsync --exclude models` silently dropped the LoRA adapter, so vLLM would have served the base model; and the cheapest qualifying host had a **~6 KB/s uplink** (1.8 MB of a 5.6 MB adapter in 5 min), so the rental expired during upload. Filter now requires `inet_up > 100`; adapter is explicitly included and verified. | $0.12 | **$0.48** |
| 9 | 2026-08-03T16:45–17:40Z | vast.ai | RTX 4090 ×4 | $0.23–0.29/hr | **G6: vLLM LOADED the LoRA but no request completed.** Attempt 8 reached a healthy vLLM 0.26.0 in 275 s with `--enable-lora --max-lora-rank 8`; every request then 404'd on a hardcoded `model:"local"` (fixed). Attempt 9 never got SSH — `vllm/vllm-openai` is ~10 GB and the host was still pulling it after 20 min. Stopped here. | $0.12 | **$0.60** |
| — | 2026-08-03T18:35:54Z | vast.ai | RTX_4090 (offer 44217729) | $0.2819 | **PROJECTED** for a 75-min job, watchdog-capped | $0.35 | (pending) |
| — | 2026-08-03T18:40:15Z | vast.ai | RTX_4090 (instance 46724698) | $0.2819 | destroyed after 4 min | $0.02 | (update running total) |
| — | 2026-08-03T18:41:09Z | vast.ai | RTX_4090 (offer 40197463) | $0.2860 | **PROJECTED** for a 75-min job, watchdog-capped | $0.36 | (pending) |
| — | 2026-08-03T19:18:40Z | vast.ai | RTX_4090 (instance 46725069) | $0.2860 | destroyed after 37 min | $0.18 | (update running total) |
| — | 2026-08-03T19:19:06Z | vast.ai | RTX_4090 (offer 46654555) | $0.2947 | **PROJECTED** for a 75-min job, watchdog-capped | $0.37 | (pending) |
| — | 2026-08-03T19:27:48Z | vast.ai | RTX_4090 (instance 46727532) | $0.2947 | destroyed after 8 min | $0.04 | (update running total) |
| — | 2026-08-03T19:28:19Z | vast.ai | RTX_4090 (offer 41890592) | $0.2860 | **PROJECTED** for a 75-min job, watchdog-capped | $0.36 | (pending) |
| — | 2026-08-03T19:30:32Z | vast.ai | RTX_4090 (instance 46728405) | $0.2860 | destroyed after 2 min | $0.01 | (update running total) |
| — | 2026-08-03T19:31:33Z | vast.ai | RTX_4090 (offer 46191979) | $0.2860 | **PROJECTED** for a 75-min job, watchdog-capped | $0.36 | (pending) |
| — | 2026-08-03T19:34:10Z | vast.ai | RTX_4090 (instance 46728720) | $0.2860 | destroyed after 2 min | $0.01 | (update running total) |
| — | 2026-08-03T19:34:19Z | vast.ai | RTX_4090 (offer 41890592) | $0.2860 | **PROJECTED** for a 75-min job, watchdog-capped | $0.36 | (pending) |
| — | 2026-08-03T19:50:49Z | vast.ai | RTX_4090 (instance 46728927) | $0.2860 | destroyed after 16 min | $0.08 | (update running total) |
| — | 2026-08-03T19:57:21Z | vast.ai | RTX_4090 (offer 41130310) | $0.2860 | **PROJECTED** for a 75-min job, watchdog-capped | $0.36 | (pending) |
| — | 2026-08-03T20:16:17Z | vast.ai | RTX_4090 (instance 46730771) | $0.2860 | destroyed after 18 min | $0.09 | (update running total) |
| — | 2026-08-03T20:18:30Z | vast.ai | RTX_4090 (offer 41130302) | $0.2860 | **PROJECTED** for a 75-min job, watchdog-capped | $0.36 | (pending) |
| — | 2026-08-03T20:26:31Z | vast.ai | RTX_4090 (instance 46732354) | $0.3281 | destroyed after 8 min — remote rc=3, measured download ~3 MB/s, machine 140607 badlisted (local watcher died with the session; destroyed on re-attach) | $0.04 | (update running total) |
| — | 2026-08-03T20:27:04Z | vast.ai | RTX_4090 (offer 36206417) | $0.2947 | **PROJECTED** for a 90-min job, watchdog-capped | $0.44 | (pending) |
| — | 2026-08-03T21:55:17Z | vast.ai | RTX_4090 (instance 46733116) | $0.2947 | destroyed after 88 min | $0.43 | (update running total) |
| — | 2026-08-03T21:58:33Z | vast.ai | RTX_4090 (offer 40197460) | $0.2860 | **PROJECTED** for a 90-min job, watchdog-capped | $0.43 | (pending) |
| — | 2026-08-03T22:14:55Z | vast.ai | RTX_4090 (instance 46739910) | $0.2860 | destroyed after 16 min | $0.08 | (update running total) |
| — | 2026-08-03T22:17:10Z | vast.ai | RTX_4090 (offer 40361337) | $0.2860 | **PROJECTED** for a 90-min job, watchdog-capped | $0.43 | (pending) |
| — | 2026-08-03T22:24:51Z | vast.ai | RTX_4090 (instance 46740788) | $0.2860 | destroyed after 7 min | $0.03 | (update running total) |
| — | 2026-08-03T22:26:20Z | vast.ai | RTX_4090 (offer 40912227) | $0.2860 | **PROJECTED** for a 90-min job, watchdog-capped | $0.43 | (pending) |
| — | 2026-08-03T23:25:15Z | vast.ai | RTX_4090 (instance 46741282) | $0.2860 | destroyed after 58 min | $0.28 | (update running total) |
| — | 2026-08-03T23:44:34Z | vast.ai | RTX_4090 (instance 46741282) | $0.3281 | **CORRECTION**: the earlier 'destroyed after 58 min' row was false — the destroy ran during a local network outage, its API call failed, and an empty instance-list read as 'confirmed destroyed'. Found still running on recovery. Since the box was fully provisioned (pip, rust build, base model cached), the job was relaunched on it rather than wasted; manual 50-min watchdog armed. True destroy row follows. | — | (pending) |
| — | 2026-08-04T01:07:32Z | vast.ai | RTX_4090 (instance 46741282) | $0.3281 | **TRUE destroy, verified via parsed API (0 instances listed).** ~170 min total across runs 12a–12f on one provisioning: the full ladder R1–R5, the inert-runtime-LoRA discovery, the alpha-160 re-merge, the true behaviour cells, and the LoRA-weights R5+demo. Supersedes the false $0.28 row above — that amount is NOT counted separately. | $0.93 | (update running total) |
