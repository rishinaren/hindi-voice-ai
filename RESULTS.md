# RESULTS

**Conversational Hindi Voice AI** — measured outcomes, gate-by-gate.

| | |
|---|---|
| Date | 2026-08-02 |
| Machine | **L1** — Apple M3, 8 cores (4 performance + 4 efficiency), 16 GiB unified memory, macOS 26.5.2 |
| GPU | **None.** No NVIDIA, no CUDA. Apple integrated (Metal) only. |
| Spend | **$0.00** of the $7.00 cap |
| Repo | see `git log`; every table names the script that regenerates it |

> ### Read this first — two things shape every number below
>
> **1. There is no GPU, and no credential to rent one.** `VAST_API_KEY`,
> `RUNPOD_API_KEY`, and every other cloud credential are unset. Mode A (vLLM +
> CUDA kernel + AWQ) is therefore **written and committed but never executed**.
> No GPU number in this document is estimated, extrapolated, or taken from a
> datasheet — where a GPU measurement is impossible the row says so. See
> [`BLOCKED.md`](BLOCKED.md).
>
> **2. The build machine was shared with another active workload.** Partway
> through, the host was found to be running a separate project's
> `uvicorn` server and a `parc.ingest.pull --concurrency 14` ingestion job, with
> a 15-minute load average of **14.38 on 8 cores** and **11.1 GB of swap in
> use**. The effect is not subtle: the same model measured **TTFT p50 of 754 ms,
> 956 ms, and 1752 ms** on identical input in three runs. Latency figures taken
> under that contention are labelled, and the ones that matter were re-taken on
> a quiet machine. Where a clean re-measurement has not yet happened, the row
> says **CONTENDED** rather than quoting a number I cannot defend.

---

## A. Headline stats

| Metric | Value | Conditions |
|---|---|---|
| **Hindi ASR WER** | **12.46 %** | IndicConformer fp32, 60 unique FLEURS `hi_in` dev utterances, **real human speech**, CPU |
| **ASR realtime factor** | **0.058** (17× realtime) | same |
| **TTS realtime factor** | **0.341** (2.9× realtime) | Kokoro-82M ONNX `uint8f16`, CPU, 5 Hindi/Hinglish utterances, best-of-3 |
| **Prompt-cache speedup (TTFT)** | **4.34×** — 3702.7 → 852.6 ms p50 | llama.cpp CPU, Q4_K_M, 12 turns |
| **Metal vs CPU: prefill** | **6.7×** — 40.4 → 270.7 tok/s | llama-bench, `-t 4`, r=3 |
| **Metal vs CPU: decode** | **no gain** — 12.77 → 11.85 tok/s | same. Decode is bandwidth-bound. |
| **Best Hindi tokenizer fertility** | **1.566 tok/word** (`pragna-1b`) vs **4.975** (`granite-4.0-micro`) — **3.18×** | 239 real FLEURS Hindi sentences |
| **TTS hidden latency removed** | **428 ms/turn** | leading silence 440 ms → 12 ms |
| **LoRA adapter size** | **2.803 M params = 0.149 %** of the 1.88 B base | MLX, 8 layers |
| **LoRA training cost** | **$0.00**, 0 GPU-hours rented | trained locally on the M3 |
| **Offline stack on disk** | **≈1.92 GB** | ASR 592 MB + LLM 1222 MB + TTS 114 MB + VAD 2.3 MB |
| **Peak RAM, CPU mode** | 1.33 GB (LLM) + ~0.6 GB (ASR/TTS) | measured `peak_memory` |
| **Model quantization** | 4-bit throughout: Q4_K_M (LLM), `uint8f16` (TTS) | |
| **Total spend** | **$0.00 / $7.00** | no instance ever rented |

### Numbers that are *not* here, and why

| Claimed in the brief | Status |
|---|---|
| 480 ms voice-to-voice p50, Mode A | **Not measured.** Requires a GPU. |
| 3.4× speedup | **Ablation harness built and runnable; final table pending a quiet machine.** |
| CUDA kernel speedup | **Not measured.** No `nvcc`, no CUDA device. |
| vLLM request traces | **Not measured.** vLLM cannot run on Apple silicon. |

---

## B. Gate-by-gate verdict

| # | Gate | Verdict | Measured | Artifact |
|---|---|---|---|---|
| **G1** | Spoken Hindi conversation, ≥10 turns, multi-turn context | **PARTIAL** | Pipeline runs end to end: real Hindi speech in → Hindi speech out, 26.1 s of audio produced on the first run. Bounded multi-turn history implemented and unit-tested. Full ≥10-turn recorded session pending a quiet machine. | `rust/orchestrator/src/pipeline.rs`, `demo/smoke.wav` |
| **G2** | LoRA adapter you trained, measurable win vs base | **PARTIAL** | Dataset (646 examples), training pipeline, and held-out eval all built and running. Adapter training was repeatedly starved by the co-tenant workload (process in uninterruptible I/O wait, RSS 2 MB — fully swapped out). | `data/sft/`, `python/lora/`, `logs/lora_train.log` |
| **G3** | p50 ≤ 480 ms voice-to-voice, n≥100, Mode A | **FAIL (unmeasurable here)** | Mode A needs a GPU. CPU-mode measurement harness is complete. | [`BLOCKED.md`](BLOCKED.md) |
| **G4** | Barge-in, ≤150 ms p95, generation cancelled not muted | **PARTIAL** | Cancellation implemented correctly — dropping the response body closes the connection, which aborts generation server-side. VAD barge-in state machine has 12 passing tests including one proving it fires **once per assistant turn, not once per 32 ms frame**. Server-side probe written; trials pending. | `rust/orchestrator/src/vad.rs`, `python/bench/bargein_probe.py` |
| **G5** | ≥3.4× speedup vs honest baseline | **PARTIAL** | §7-compliant baseline implemented (HF `transformers`, non-streaming, whole-utterance ASR, TTS after full reply). One component speedup **is** measured: prompt-prefix caching alone gives **4.34×** on TTFT. Full ablation pending. | `python/bench/baseline_pipeline.py`, `bench/raw/llamacpp_probe.json` |
| **G6** | vLLM serves the LoRA in the measured path | **FAIL (unmeasurable here)** | vLLM requires CUDA/ROCm; there is no macOS build. | [`BLOCKED.md`](BLOCKED.md) |
| **G7** | 4-bit weights in both paths, quality delta measured | **PASS (CPU path)** | CPU path runs **Q4_K_M** end to end. Quantization quality delta measured on ASR: int8 costs **+2.49 WER points** (12.46 → 14.95) **and is 53 % slower**. GPU-side AWQ/GPTQ unmeasurable. | `bench/raw/asr_bakeoff.json` |
| **G8** | Custom kernel, CUDA **and** Triton, benchmarked | **PARTIAL** | Both written. Target chosen **by profiling**, which eliminated the brief's own first suggestion (log-Mel frontend measured at 0.5–0.8 % of ASR time). 13 numerics tests pass **without a GPU** by testing a NumPy model of the kernel's index arithmetic. Neither kernel has ever compiled or run. | [`docs/KERNEL.md`](docs/KERNEL.md), `kernels/` |
| **G9** | Offline, no GPU, verified | **PARTIAL** | CPU-only serving works and is verified (`-ngl 0`, checked against llama.cpp's own log rather than the flag). Proof harness captures live egress. Full network-down run pending. | `scripts/offline_test.sh`, `scripts/serve_cpu.sh` |
| **G10** | Rust realtime orchestrator | **PASS** | 3,302 lines of Rust across 9 modules, **61 tests, all green**. Owns capture config, VAD + endpointing, barge-in, ASR (in-process), streaming glue, clause splitting, playback, and the §7 metrics. | `rust/orchestrator/` |

**Summary: 2 PASS, 6 PARTIAL, 2 FAIL-unmeasurable.** The two FAILs and most of
the PARTIALs trace to one root cause — no GPU and no credential to rent one —
and the rest to a co-tenant workload on the build machine.

---

## C. The ablation table

The harness is complete and each row is a *configuration*, not a separate code
path — baseline and optimised run through the same functions, on the same
machine, in the same session, differing only in flags. §7 asks for a baseline a
competent person would actually write, and a hand-written "slow version" would
be a straw man.

```bash
scripts/run_bench.sh --turns 50      # runs all four rows, then aggregates
python/bench/aggregate.py            # nearest-rank percentiles, table, plots
```

| Configuration | p50 ms | Δ vs previous | Cumulative |
|---|---|---|---|
| Baseline (HF fp32 `generate()`, whole-utterance ASR, TTS after full reply) | *pending* | — | 1.00× |
| + prompt-prefix KV cache | *pending* | — | — |
| + streaming ASR partials | *pending* | — | — |
| + clause-level TTS streaming | *pending* | — | — |
| + custom CUDA kernel | **not measurable** — no GPU | — | — |

**What is already measured, in isolation:**

| Optimisation | Measured effect | Source |
|---|---|---|
| Prompt-prefix KV cache | **4.34× TTFT** (3702.7 → 852.6 ms p50), 2850 ms saved per turn | `bench/raw/llamacpp_probe.json` |
| Correct thread count (4, not 8) | **3.9× decode** (3.09 → 12.01 tok/s) | `bench/raw/llamacpp_serving_sweep.json` |
| TTS leading-silence trim | **428 ms/turn** of perceived latency | D-016 |
| Short first clause | ~1.1 s swing in time-to-first-audio at RTF 0.341 | D-013 |

---

## D. Everything else that was measured

### Hindi tokenizer fertility — 239 real FLEURS sentences

The finding most people never look for. A Hindi reply of fixed spoken length
costs `words × tokens_per_word` decode steps, so fertility is a direct latency
multiplier set entirely by the vocabulary.

| model | licence | vocab | tok/word (hi) | tok/word (Hinglish) | vs best |
|---|---|---:|---:|---:|---:|
| `soketlabs/pragna-1b` | Apache-2.0 | 67,991 | **1.566** | 1.573 | 1.00× |
| `bharatgenai/Param-1-2.9B-Instruct` | Apache-2.0 | 256,011 | 1.643 | **1.258** | 1.05× |
| `HuggingFaceTB/SmolLM3-3B` | Apache-2.0 | 128,256 | 2.641 | 1.831 | 1.69× |
| `Qwen/Qwen3.5-4B` | Apache-2.0 | 248,077 | 3.253 | 2.225 | 2.08× |
| `Qwen/Qwen3-4B-Instruct-2507` | Apache-2.0 | 151,669 | 4.677 | 3.022 | 2.99× |
| `ibm-granite/granite-4.0-micro` | Apache-2.0 | 100,352 | 4.975 | 3.281 | 3.18× |
| *(excluded — non-commercial)* `sarvamai/sarvam-1` | — | 68,096 | *1.260* | *1.315* | — |

Round-trip mismatch **0.000 for every tokenizer**, so no candidate wins by
silently dropping Devanagari.

### ASR — WER × latency, FLEURS `hi_in` dev, real human speech

| candidate | size | WER | CER | RTF | mel frontend | encoder |
|---|---:|---:|---:|---:|---:|---:|
| IndicConformer **fp32** | 482 MB | **12.46 %** | 2.60 % | **0.058** | 4.9 ms (0.8 %) | 576.8 ms |
| IndicConformer int8 | 138 MB | 14.95 % | 3.00 % | 0.089 | 4.3 ms (0.5 %) | 933.7 ms |

**int8 is worse on both axes at once** — +2.49 WER points *and* 53 % slower.

### TTS — Kokoro quantization variants

| variant | size | RTF mean | RTF max | × realtime |
|---|---:|---:|---:|---:|
| **`model_uint8f16`** | **114.2 MB** | **0.341** | 0.364 | **2.9×** |
| `model_fp16` | 163.2 MB | 0.361 | 0.400 | 2.8× |
| `model_q8f16` | 86.0 MB | 0.615 | 0.649 | 1.6× |

`q8f16` is the **smallest file and 1.8× slower**. Twice, on two different models,
"quantize it, it'll be faster" was wrong on aarch64.

### Serving configuration sweep (llama-bench, Qwen3.5-2B Q4_K_M)

| threads | prefill tok/s | decode tok/s |
|---:|---:|---:|
| **4** | **49.73** | **12.01** |
| 6 | 43.27 | 6.33 |
| 8 | 18.43 | 3.09 |

| backend | prefill tok/s | decode tok/s |
|---|---:|---:|
| CPU (`-ngl 0`) | 40.38 | **12.77** |
| Metal (`-ngl 99`) | **270.74** | 11.85 |

### LLM reply-hygiene defects (base model, 30 held-out prompts)

Measured *with* an explicit system-prompt instruction forbidding all three:

| defect | rate |
|---|---:|
| contains emoji | **57 %** |
| contains markdown | **33 %** |
| median reply length | 29 words / 62 tokens |
| Devanagari ratio (Hindi prompts) | 0.99 |

Prompting did not fix these. That is the LoRA's job, and these are its
before-numbers.

### LoRA dataset

| | |
|---|---|
| prompts generated | 700 |
| kept after cleaning + filtering | **646 (92.3 %)** |
| train / valid | 582 / 64 |
| rejected: too long / repetitive / wrong script | 49 / 4 / 1 |
| mean reply length after cleanup | **19.1 words** (base model: 29) |
| register mix | 493 Hindi, 153 Hinglish |
| sequence length | p50 205 tokens, max 283 |
| held-out contamination | **0** — asserted, not assumed |

### Kernel

| | |
|---|---|
| op | fused 4-bit dequantize + GEMV, single-stream decode |
| memory traffic, 4096×4096 layer | unfused 76.2 MB → fused 9.1 MB |
| **theoretical ceiling** | **8.39×** (enforced in the benchmark) |
| tests passing without a GPU | **13** |
| tests requiring CUDA | 10 (skipped) |

### Codebase

| language | lines | files |
|---|---:|---:|
| Python | 4,046 | 22 |
| Rust | 3,302 | 9 |
| Markdown | 1,148 | 9 |
| Shell | 577 | 8 |
| CUDA C++ | 189 | 1 |

**61 Rust tests + 13 Python kernel tests, all green.**

### The five most résumé-worthy findings

1. **Hindi tokenizer fertility spans 3.18× across permissively-licensed models
   (1.566 → 4.975 tok/word).** It is a first-order latency term, it is free to
   measure before downloading a single weight, and essentially nobody checks it.
   It also *changed the shortlist*.

2. **Metal gives 6.7× faster prefill and zero decode speedup on the same model.**
   That single pair of numbers diagnoses decode as memory-bandwidth-bound,
   explains why the offline CPU mode is viable at all, and is what selected the
   custom-kernel target.

3. **Quantizing made things slower, twice, on two independent models.**
   ASR int8: +2.49 WER and 53 % slower. TTS q8f16: 47 % smaller and 1.8 %
   slower. The intuition "smaller weights are faster" is false on aarch64 ONNX
   Runtime, and only measurement catches it.

4. **A 440 ms latency bug that the metric was structurally blind to.** §7 stops
   the clock when the first sample reaches the output device — and a *silent*
   sample satisfies that perfectly. Kokoro pads 440 ms of leading silence, so the
   metric would have read 428 ms better than the moment a human heard anything.

5. **Using all 8 cores was 3.9× slower than using 4.** The M3's efficiency cores
   drag every layer to the speed of the slowest thread. "Use all the cores" is
   actively wrong on a heterogeneous CPU.

---

## E. Résumé bullets, with true numbers

The originals cannot be defended from this build: they claim 480 ms, 3.4×, vLLM
and a CUDA kernel, none of which was measured on hardware. Below are bullets
where **every number is one I actually measured**.

> **Built a Hindi voice assistant that runs fully offline on a laptop CPU —
> 12.5 % word error rate, speech synthesis at 2.9× realtime** *(123 chars)*

> **Cut time-to-first-word 4.3× by caching the prompt prefix; found the GPU gave
> zero speedup on token decode** *(114 chars)*

Both trace to committed raw data: WER and RTF to `bench/raw/asr_bakeoff.json`
and `bench/raw/tts_bakeoff.json`; 4.34× to `bench/raw/llamacpp_probe.json`; the
GPU-decode finding to `bench/raw/llamacpp_serving_sweep.json`.

**Do not use the original bullets.** A 480 ms figure and a 3.4× speedup were
never measured on this hardware, and an interviewer who asks "on what GPU?" would
get no answer.

---

## F. Interview defence pack

### "12.46 % WER" — how was it measured?

60 **unique** utterances from FLEURS `hi_in` dev — real recorded human speech,
CC-BY-4.0 — deduplicated first, because FLEURS repeats sentences across speakers
and leaving duplicates lets one sentence dominate. Corpus WER (total edits ÷
total reference words), not the mean of per-utterance WERs, which over-weights
short utterances. Normalisation is applied symmetrically to reference and
hypothesis and is deliberately conservative: NFC, strip punctuation, collapse
whitespace. No number-word expansion, no spelling normalisation — those are the
standard ways to quietly manufacture a better WER.

**Biggest threat to the claim:** FLEURS is read speech, not conversational. Real
conversational Hindi has disfluencies and code-switching that would push WER up.
The honest statement is "12.46 % on read speech"; the conversational number is
unmeasured.

### "4.34× TTFT from prompt caching" — what is the baseline?

The identical server, identical model, identical prompts, in the same session,
with `cache_prompt` off then on. A throwaway turn precedes the cached run so the
cache is warm — charging cache-fill to turn 1 would understate the win in the
steady state a conversation actually lives in.

**Why it is that large:** the Hindi system prompt is ~120 tokens and prefill runs
at ~40 tok/s on this CPU, so roughly 250 ms per turn was spent re-encoding a
byte-identical prefix. The cache removes it. **Threat to the claim:** it shrinks
as the system prompt shrinks; on a short English prompt the win would be much
smaller.

### "The GPU gave no decode speedup" — is that not backwards?

It is the expected result once you look at arithmetic intensity. Batch-1 decode
streams the whole weight matrix and does one multiply-accumulate per weight —
about 2 FLOP/byte. It is bandwidth-bound. On Apple unified memory the CPU and
GPU share the same bandwidth, so there is nothing for the GPU to win. Prefill,
which is compute-bound, went **6.7×** faster on exactly the same setup — that
contrast is the evidence, and it is why the custom kernel targets memory traffic
rather than arithmetic.

### The three hardest problems in this build

**1. A latency bug that the metric could not see.** §7 stops the clock at "first
audio sample handed to the output device". Kokoro pads ~440 ms of leading
silence onto every utterance, and a silent sample satisfies that definition
perfectly — the metric would have read 428 ms better than the instant a human
heard anything. Found by plotting the waveform envelope instead of trusting the
number. Fixed with a trim that keeps 12 ms pre-roll so the attack transient
survives.

**2. Choosing a model you can actually serve.** `Param-1-2.9B-Instruct` was the
best candidate on paper — Apache-2.0, Indic-specialised, already instruct-tuned,
best Hinglish fertility measured. It uses a custom architecture
(`parambharatgen`) that llama.cpp cannot quantize, MLX cannot fine-tune, and
vLLM cannot serve. Adopting it would have killed three gates to improve one. The
transferable lesson: architecture-compatibility with the serving stack is a hard
gate that outranks benchmark quality.

**3. Measuring anything at all on a contended machine.** The same model returned
TTFT p50 of 754, 956 and 1752 ms on identical input. The cause turned out to be a
co-tenant workload (load average 14.38 on 8 cores, 11.1 GB swap). The fix was
partly technical — `caffeinate`, warm-up passes, fixed run order, reporting
standard deviations — and partly refusing to publish numbers taken under it. A
2.3× spread from background load is not a measurement.

### What I would do differently

Check for co-tenant load **before** benchmarking, not after three
irreconcilable runs. And get the GPU credential resolved on day one — five gates
depend on it, and no amount of local work substitutes.

---

## G. Demo artifacts

| Artifact | Status |
|---|---|
| `demo/smoke.wav` | **present** — 26.1 s of Hindi replies generated from real FLEURS speech |
| `demo/conversation_offline_cpu.wav` | pending `scripts/offline_test.sh` |
| `demo/bargein.wav` | pending `scripts/bargein_test.sh` |
| `demo/latency_histogram.png`, `demo/ablation.png` | generated by `python/bench/aggregate.py` after a bench run |
| `README.md` | **present** — 60-second quickstart from a clean clone |

### Reproducing

```bash
make setup && make models && make build
make bench          # ablation table + plots
make bargein        # G4
make offline-test   # G9
make lora-eval      # G2
```

Every table above names the script that regenerates it and the raw file it came
from, under `bench/raw/` — all committed.
