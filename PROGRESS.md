# PROGRESS

Continuously updated so an interrupted session can resume.

**Budget spent:** $0.60 / $7.00 across 9 rentals. All destroyed; verified 0 running.
**Open blocks:** none. G6 remains PARTIAL for a logistics reason, not a blocker:
vLLM loads the LoRA, but the ~10 GB image pull exceeds a short rental on most
hosts. Next attempt should pre-pull or pick on measured download speed.
**Standing hazard:** the build machine is shared with another project's workload
(D-019). Check `uptime` before trusting any latency number.

| Phase | State |
|---|---|
| P0 environment | ✅ complete |
| P1 component bake-off | ✅ complete |
| P2 Rust orchestrator | ✅ complete — end-to-end turn works, 61 tests green |
| P3 honest baseline | ✅ harness written (`python/bench/baseline_pipeline.py`), run pending |
| P4 LoRA | 🔄 dataset ✅, training in progress, eval harness ✅ |
| P5 serving + streaming | ✅ CPU path complete and measured; vLLM blocked |
| P6 custom kernel | ✅ written (CUDA + Triton), ✅ verified without a GPU, ❌ unmeasurable |
| P7 barge-in | ✅ implemented + 12 tests; server-side probe written, trials pending |
| P8 offline mode | ✅ CPU-only serving verified; full proof run pending |
| P9 full harness | ✅ built (`scripts/run_bench.sh`), full run pending |
| P10 deliverables | ✅ `RESULTS.md`, `README.md`, `docs/*` written |

---

## What is measured and committed

All raw output lives in `bench/raw/` and every table names the script that
regenerates it.

| Measurement | Result | File |
|---|---|---|
| Hindi tokenizer fertility, 7 models, 239 real sentences | 1.566 → 4.975 tok/word (**3.18× spread**) | `tokenizer_fertility.json` |
| ASR WER × latency, real human speech | **12.46 % WER, RTF 0.058** (fp32) | `asr_bakeoff.json` |
| ASR int8 quantization delta | **+2.49 WER points AND 53 % slower** | `asr_bakeoff.json` |
| TTS variant sweep | **RTF 0.341, 114 MB** (`uint8f16`) | `tts_bakeoff.json` |
| LLM generation + defect rates | TTFT p50 586 ms; **57 % emoji, 33 % markdown** | `llm_bakeoff.json` |
| Prompt-prefix cache | **4.34× TTFT** (3702.7 → 852.6 ms) | `llamacpp_probe.json` |
| Thread + backend sweep | 4 threads optimal; **Metal 6.7× prefill, 0× decode** | `llamacpp_serving_sweep.json` |
| Kernel traffic model | **8.39× ceiling**, 13 tests pass without a GPU | `kernels/tests/` |
| SFT dataset | 646/700 kept (92.3 %), 19.1 words mean | `data/sft/dataset_stats.json` |

---

## Findings that changed the plan

1. **No GPU and no credential.** G3/G6 unmeasurable; G8 unverifiable. Everything
   else moved to CPU and got measured properly. (`BLOCKED.md`)
2. **Disk hit zero mid-build** at 12.4 GB free. Forced delete-after-measure
   discipline. Later relieved to 35 GB by the user. (D-011)
3. **The brief's own first kernel target was wrong for this system** — the
   log-Mel frontend is 0.5–0.8 % of ASR time. Measurement redirected the kernel
   to 4-bit decode. (`docs/KERNEL.md`)
4. **Quantization made things slower, twice.** ASR int8 and TTS q8f16 both. (D-012)
5. **A 440 ms latency bug the metric was blind to** — Kokoro's leading silence
   satisfies "first sample handed to the device" while the user hears nothing.
   (D-016)
6. **`--mask-prompt` trained on literally nothing** — loss exactly 0.000 for 140
   iterations, checkpoints written, no error. (D-018)
7. **The build machine is shared.** Identical input gave TTFT of 754/956/1752 ms.
   (D-019)

---

## To finish, in priority order

Each is a single command; all harnesses are built and tested.

```bash
make lora-eval          # G2  — base vs LoRA on the held-out set
scripts/run_bench.sh --turns 50   # G5  — the ablation table + plots
make bargein            # G4  — 30 trials, verified server-side
make offline-test       # G9  — network-down run with egress capture
```

Then update `RESULTS.md` sections A, B, C and the pending rows in D.

**If a GPU appears** (set `VAST_API_KEY` or `RUNPOD_API_KEY`), additionally:

```bash
python kernels/build_cuda.py && pytest kernels/tests -q   # 10 more tests
python kernels/bench.py --shapes 4096x4096 --iters 200    # G8 numbers
```

---

## Known gaps, stated plainly

- **No live-microphone session recorded.** The replay path (§7's repeatability
  requirement) works; `cpal` capture is wired for device enumeration but the
  live loop is not exercised.
- **Ablation table has no numbers yet.** The harness runs; the full 4×50-turn
  sweep needs a quiet machine.
- **Neither GPU kernel has ever compiled.** Semantics and index arithmetic are
  verified; the compiled artifacts are not.
- **LoRA adapter is small** (4 layers, 80 iterations) — sized to complete on a
  contended 16 GiB laptop, not to maximise quality.
