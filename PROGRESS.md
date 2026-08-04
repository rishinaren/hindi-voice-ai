# PROGRESS

**Budget:** $0.60 / $7.00 across 9 rentals. All destroyed; verified 0 running.
**Open blocks:** none. G6 is partial for logistics, not capability — see below.
**Standing hazard:** this machine is shared. Run `scripts/preflight.sh` before
trusting any latency number; it gates on load *stability*, memory, competing
processes, thermal throttling and AC power.

| Phase | State |
|---|---|
| P0 environment | ✅ complete |
| P1 component bake-off | ✅ complete |
| P2 Rust orchestrator | ✅ complete — 67 tests, live-mic path built |
| P3 honest baseline | ✅ measured (30 turns, it is the ablation's row 1) |
| P4 LoRA | ✅ trained + evaluated; win measured, regression documented |
| P5 serving + streaming | ✅ CPU path measured end to end |
| P6 custom kernel | ✅ **measured on an RTX 4090**, 22/22 tests |
| P7 barge-in | ✅ 30 trials, cancellation proven server-side |
| P8 offline mode | ✅ verified: 0 non-loopback connections, 0 GPU layers |
| P9 full harness | ✅ 119-turn ablation + plots |
| P10 deliverables | ✅ `RESULTS.md`, `README.md`, `docs/*`, demo audio |

---

## Measured and committed

| Measurement | Result | File |
|---|---|---|
| **End-to-end ablation** | **21165 → 7243 ms p50 = 2.92×** (119 turns) | `bench/results/ablation.json` |
| **CUDA kernel** | **46–63×** vs PyTorch, **540.8 GB/s** (54 % of peak) | `bench/raw/kernel_microbench.json` |
| **Triton kernel** | 7.5× — hand-written CUDA is **8.5× faster** | same |
| **LoRA win** | emoji 56.7→0 %, markdown 33.3→0 %, 29→10 words | `bench/raw/lora_eval.json` |
| **LoRA regression** | repetition loops in ~10 % of replies (worst: 41 words) | same |
| **Offline proof** | 0 non-loopback connections, 0 GPU layers, 10 turns | `bench/results/offline/offline_proof.txt` |
| **Barge-in** | **0 tokens** decoded after onset (cap 400), 30/30 | `bench/results/bargein/bargein.json` |
| ASR | **12.46 % WER, RTF 0.058**, real human speech | `bench/raw/asr_bakeoff.json` |
| TTS | RTF 0.341, 114 MB | `bench/raw/tts_bakeoff.json` |
| Tokenizer fertility | 1.566 → 4.975 tok/word (**3.18× spread**) | `bench/raw/tokenizer_fertility.json` |
| Prompt cache | **4.34×** TTFT standalone; 1.84× end-to-end | `bench/raw/llamacpp_probe.json` |
| Thread/backend sweep | 4 threads optimal; **Metal 6.7× prefill, 0× decode** | `bench/raw/llamacpp_serving_sweep.json` |

---

## What is NOT done

1. ~~G6 — vLLM serving the LoRA~~ **DONE** (2026-08-03, twelfth attempt):
   vLLM serves the LoRA-merged weights, 50 measured turns, behaviour delta on
   the served model emoji 43.3→0.0 % / markdown 3.3→0.0 %. Three silent
   no-ops were excavated to get there (key nesting, an 8× scale-convention
   error, and an inert runtime-LoRA path for this arch) — D-027/D-030.
2. ~~G3 — Mode-A latency~~ **MEASURED, and the gate honestly fails**:
   p50 **1588 ms** vs the 480 ms target (p95 1760, n=50, real speech).
   The GPU reduced the LLM stage to 51 ms; **96 % of the remaining turn is
   first-clause TTS synthesis** — the next optimisation target is Kokoro
   (streaming vocoder, shorter first clause, or a faster synthesizer), not
   the language model. Mode-A speedup: **3.50×** (3.62× on LoRA weights),
   which MEETS the ≥3.4× G5 target with its composition stated.
3. **G1 — live microphone session.** The path is built (`live.rs`, `audio.rs`,
   `hindi-voice-orchestrator converse`) and compiles, but **every measured turn
   is replayed audio.** This needs a human to speak Hindi at the machine.
4. **G4 — the ≤150 ms audio-cessation figure, on its strictest reading.** Now
   instrumented end to end (`bench/results/bargein/cessation.json`, 30 trials):
   speech-onset → silent device is **98 ms p50**, but **972 ms p95** because
   several corpus utterances ease in with 200–900 ms of soft lead-in the
   echo-rejecting VAD does not immediately call speech. Detection → silence is
   10.5 ms p95 — the flush path is not the bottleneck, detection is. Reported
   as a miss on the strict definition, with all three readings.
5. **G5 — the 3.4× target.** Measured 2.92×. Missed.

---

## Findings that changed the plan

1. **The brief's own first kernel target was wrong for this system.** The log-Mel
   frontend is 0.5–0.8 % of ASR time; measurement redirected the kernel to 4-bit
   decode, which then hit 63×. (`docs/KERNEL.md`)
2. **Quantization made things slower, twice** — ASR int8 and TTS q8f16. (D-012)
3. **A 440 ms latency bug the metric was blind to** — Kokoro's leading silence
   satisfies "first sample handed to the device" while the user hears nothing.
   (D-016)
4. **`--mask-prompt` trained on literally nothing** — loss exactly 0.000 for 140
   iterations, checkpoints written, no error. (D-018)
5. **A traffic-ceiling guard fired and the guard was wrong**, not the kernel.
   (D-021)
6. **Two of my own guards substituted invented numbers for measured ones** and
   rejected good hosts. (D-024)
7. **`streaming_asr` was plumbed but never read**, so one ablation row measured
   nothing. Found by grepping, not by trusting a comment — then *implemented*:
   the Conformer encode now runs speculatively during the 320 ms VAD hangover,
   taking ASR-after-endpoint from ~169 ms to ~2 ms with byte-identical
   transcripts on a paired check. Honestly small end to end, because ASR was
   under 2 % of the turn. (D-026, commit `2caec70`)

---

## Commands

```bash
scripts/preflight.sh                 # is this machine fit to benchmark?
scripts/run_bench.sh --turns 30      # the 4-row ablation + plots
scripts/offline_test.sh --turns 10   # G9 proof
make bargein                         # G4, 30 trials
scripts/gpu/provision.sh --dry-run   # price a rental without creating one
scripts/gpu/destroy_all.sh --force   # emergency stop
```
