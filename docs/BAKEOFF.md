# P1 — Component bake-off

Every number here was measured on **Machine L1** (Apple M3, 8 cores, 16 GiB,
macOS 26.5.2), CPU-only unless stated. Raw outputs are in `bench/raw/`; each
table names the script that regenerates it.

Commit: see `git log` for the P1 commit. Date: 2026-08-02.

---

## 1. Candidate discovery

Before benchmarking anything, the brief's mid-2026 component list was checked
against what actually exists and is actually usable.

```bash
python python/bake_off/discover.py       # what exists
python python/bake_off/inspect_repos.py  # license, size, format, gating
```

Two candidates from the brief died at this stage, both silently if you trust Hub
metadata:

| Candidate | Outcome | Why |
|---|---|---|
| `ai4bharat/indicconformer_stt_hi_*` | **unusable** | HF-**gated**; needs `HF_TOKEN`, which is unset |
| `ai4bharat/indic-conformer-600m-multilingual` | **unusable** | also gated |
| `ai4bharat/indic-parler-tts` | **unusable** | gated **and** 3.7 GB **and** 880 M params — not realtime on CPU |
| `google/gemma-3-4b-it` | **unusable** | gated |
| Piper Hindi | **does not exist** | no Hindi voice published on the Hub |

The build stays credential-free because a **non-gated MIT ONNX mirror** of
IndicConformer Hindi exists: `OpenVoiceOS/ai4bharat-indicconformer-hi-onnx`.
Without it, the ASR half of this project would have been blocked on `HF_TOKEN`.

---

## 2. LLM stage 1 — Hindi tokenizer fertility

```bash
python python/bake_off/tokenizer_fertility.py
# raw: bench/raw/tokenizer_fertility.json
```

Corpus: **239 real Hindi sentences** from FLEURS `hi_in` dev (CC-BY-4.0), plus a
10-sentence Hinglish code-switch set. Tokenizers only — no weights downloaded.

**Why this is measured first.** A spoken Hindi reply of fixed length costs
`words × tokens_per_word` decode steps. At a fixed tokens/sec, fertility is a
direct multiplier on generation latency, and it is set entirely by the
vocabulary — before any model quality question is asked.

| model | licence | vocab | **tok/word (hi)** | tok/char | bytes/tok | tok/word (Hinglish) | vs best |
|---|---|---:|---:|---:|---:|---:|---:|
| `soketlabs/pragna-1b` | Apache-2.0 | 67,991 | **1.566** | 0.311 | 8.37 | 1.573 | 1.00× |
| `bharatgenai/Param-1-2.9B-Instruct` | Apache-2.0 | 256,011 | 1.643 | 0.327 | 7.98 | **1.258** | 1.05× |
| `bharatgenai/Param-1` | Apache-2.0 | 256,000 | 1.643 | 0.327 | 7.98 | 1.258 | 1.05× |
| `HuggingFaceTB/SmolLM3-3B` | Apache-2.0 | 128,256 | 2.641 | 0.525 | 4.96 | 1.831 | 1.69× |
| `Qwen/Qwen3.5-4B` | Apache-2.0 | 248,077 | 3.253 | 0.647 | 4.03 | 2.225 | 2.08× |
| `Qwen/Qwen3-4B-Instruct-2507` | Apache-2.0 | 151,669 | 4.677 | 0.930 | 2.80 | 3.022 | 2.99× |
| `ibm-granite/granite-4.0-micro` | Apache-2.0 | 100,352 | 4.975 | 0.989 | 2.63 | 3.281 | 3.18× |
| *(excluded)* `sarvamai/sarvam-1` | **non-commercial** | 68,096 | *1.260* | *0.250* | *10.40* | *1.315* | — |

**Headline:** `granite-4.0-micro` needs **3.18× more decode steps than
`pragna-1b` to say the same Hindi sentence.** Nothing about the model's speed or
quality is involved — that is pure vocabulary.

**Validity check:** round-trip mismatch rate was **0.000 for every tokenizer**,
so no candidate is winning by silently dropping Devanagari.

### What got eliminated here, and why it was not obvious

- **`sarvam-1` had the best fertility of anything tested (1.260) and was still
  rejected.** Its HF card carries *no* licence tag; its `LICENSE.md` is a
  **non-commercial** licence. Trusting Hub metadata would have put
  non-commercial weights into a portfolio artifact.
- **`Param-1-2.9B-Instruct` was the strongest candidate on paper** — Apache-2.0,
  Indic-specialised, *already instruct-tuned*, best Hinglish fertility — and was
  rejected on **architecture compatibility**. Its `config.json` declares
  `model_type: parambharatgen` with custom modelling code, so llama.cpp cannot
  quantize it (no GGUF exists anywhere), MLX-LM cannot fine-tune it, and vLLM
  cannot serve it. Adopting it would have killed G2, G6 and G9 at once.
- **`SmolLM3-3B` tokenizes Devanagari well and does not speak Hindi.** Its card
  lists en/fr/es/it/pt/zh/ar/ru. Good tokenization ≠ language competence; the
  vocab is inherited from Llama-3.

Full reasoning: `DECISIONS.md` D-007 … D-010.

---

## 3. ASR — WER × latency

```bash
python python/bake_off/asr_bakeoff.py --limit 60
# raw: bench/raw/asr_bakeoff.json
```

Set: **60 unique** FLEURS `hi_in` dev utterances (deduplicated — FLEURS repeats
sentences across speakers, and leaving duplicates in lets one sentence dominate
the corpus WER). Real recorded human speech, not TTS output.

| candidate | size MB | **WER %** | CER % | **RTF** | mel ms | encoder ms | mel % of ASR | load s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `indicconformer_fp32` | 482.1 | **12.46** | 2.60 | **0.058** | 4.9 | 576.8 | 0.8 % | 1.4 |
| `indicconformer_int8` | 137.7 | 14.95 | 3.00 | 0.089 | 4.3 | 933.7 | 0.5 % | 0.7 |

**Chosen: `indicconformer_fp32`.**

**The int8 quantisation is worse on both axes at once.** It costs **+2.49 WER
points** (12.46 → 14.95, a 20 % relative degradation) *and* it is **53 % slower**
(RTF 0.089 vs 0.058). The only thing it buys is 344 MB of disk, which this
machine has. This is the measured "quality delta from quantisation" §7 asks for,
and it points the opposite way to the usual assumption.

**Finding that redirected P6:** the log-Mel frontend is **0.5–0.8 % of ASR
time** (≈4.9 ms of ≈580 ms). §6 lists it first among custom-kernel candidates,
but a kernel there is capped at under 1 % end-to-end no matter how good it is.
The kernel target moves to a real hotspot — see `docs/KERNEL.md`.

---

## 4. TTS — Kokoro quantisation variants

```bash
python python/bake_off/tts_bakeoff.py --variants model_fp16 model_q8f16 model_uint8f16 --save-audio
# raw: bench/raw/tts_bakeoff.json ; audio: bench/tts_samples/
```

5 Hindi + Hinglish utterances, best-of-3 per utterance, CPU, 24 kHz output,
voice `hf_alpha`. Kokoro has **4 Hindi voices**: `hf_alpha`, `hf_beta` (female),
`hm_omega`, `hm_psi` (male).

| variant | size MB | **RTF mean** | RTF max | × realtime | session init s |
|---|---:|---:|---:|---:|---:|
| **`model_uint8f16`** | **114.2** | **0.341** | 0.364 | **2.9×** | 1.05 |
| `model_fp16` | 163.2 | 0.361 | 0.400 | 2.8× | 0.78 |
| `model_q8f16` | 86.0 | 0.615 | 0.649 | 1.6× | 1.21 |

**Chosen: `model_uint8f16`** — smallest *and* fastest of the usable variants.

**The same counter-intuitive result as ASR:** `model_q8f16` is the **smallest
file** (86 MB, 47 % below fp16) and is **1.8× slower**. Smaller weights did not
mean faster inference. ONNX Runtime's int8 paths on aarch64 fall back to kernels
markedly less optimised than the fp16 ones, and dequantisation overhead exceeds
the bandwidth saving for a model this small.

Twice now, on two different models, "quantize it, it'll be faster" was wrong on
this hardware. That is why §11 says measure instead of assuming.

**Defect found:** the Hinglish sample peaks at **1.258** on fp16 — it clips. The
playback path applies a soft limiter rather than letting the DAC hard-clip.

---

## 5. LLM stage 2 — Hindi generation

```bash
python python/bake_off/llm_bakeoff.py --models models/mlx/qwen3.5-2b-4bit
# raw: bench/raw/llm_bakeoff.json
```

> **Measurement-hygiene note.** The first pass of this table was taken while
> model downloads and a `cargo` build were running, and the same model measured
> TTFT p50 of 754 ms, 956 ms and 1752 ms across three runs on identical input.
> Those numbers describe machine contention, not the model. They are **not**
> reported here. The table below was re-measured on a quiet machine under
> `caffeinate` with two warm-up passes; §8 forbids reporting a number I cannot
> defend, and a 2.3× spread from background load is exactly that.

30 prompts (23 Hindi, 7 Hinglish), MLX 4-bit on the M3's Metal backend,
`max_tokens=96`.

| model | TTFT p50 | gen tok/s | prefill tok/s | gen tokens p50 | Devanagari ratio | words p50 | peak GB | load s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.5-2b-4bit` | **585.9 ms** | 24.3 | 472.0 | 62 | 0.99 | 29 | 1.33 | 3.5 |
| `qwen3.5-4b-4bit` | ~1750 ms | 11.8 | — | 73 | 0.99 | 29 | 1.34 | 11.0 |

The 4 B was measured under load and is reported only as an order-of-magnitude
comparison (hence `~`); it was ~2× slower on both TTFT and throughput and was
deleted rather than re-measured, because 11.8 tok/s cannot support this budget
at any level of measurement precision.

**TTFT of 586 ms already exceeds the entire 480 ms voice-to-voice budget**, with
ASR and TTS still to pay for. The cause is visible in the numbers: prefill runs
at 472 tok/s and the Hindi system prompt is ~120 tokens, so ≈250 ms of that 586
is spent re-encoding a prompt that is **identical on every single turn**. That
observation is what makes prompt-prefix KV caching the first optimisation in the
P5 ablation rather than a micro-tweak.

### Reply-hygiene defects, quantified

Measured over the same 30 replies, with an explicit system-prompt instruction
forbidding all three:

| defect | rate | why it matters |
|---|---:|---|
| contains emoji | **57 %** | unpronounceable; stalls Kokoro or gets read as a description |
| contains markdown | **33 %** | `**` is read aloud or chokes the G2P |
| reply length | 29 words / 62 tokens p50 | brief asks for 1–3 spoken sentences; each extra sentence is 20–40 decode steps |

Prompting did not fix these — the instruction was present and ignored more than
half the time. That is the P4 LoRA's job, and the numbers above are its
before-baseline. `clause::sanitize_for_tts` additionally strips emoji and
markdown deterministically in the hot path, because a generative fix is a
probability and the TTS front-end needs a guarantee.

### Qualitative findings, stable across every run

1. **Hindi output quality is genuinely good.** Devanagari ratio ≈ 0.99 on Hindi
   prompts — the model answers Hindi in Hindi, and handles Hinglish prompts by
   code-switching back naturally.
2. **It emits emoji in a large share of replies** despite an explicit
   system-prompt instruction not to. Emoji are unpronounceable: they either stall
   Kokoro or get read as a description.
3. **It emits markdown** — `**bold**`, numbered lists — for procedural questions.
   A TTS engine reads `**` aloud or chokes.
4. **Replies run ~29 words / 96 tokens**, frequently hitting the token cap, when
   the brief asks for 1–3 spoken sentences. Every extra sentence is ~20–40 more
   decode steps.

(2), (3) and (4) are precisely what the LoRA in P4 is for, and (2)/(3) are
additionally guarded deterministically by `clause::sanitize_for_tts` — a
generative fix is a probability, not a guarantee.

---

## 6. Selected stack

| Stage | Choice | Licence | Size | Key measured number |
|---|---|---|---:|---|
| VAD | Silero VAD v5 ONNX | MIT | 2.3 MB | 32 ms frames |
| ASR | IndicConformer Hindi ONNX fp32 | MIT | 482 MB | **WER 12.46 %, RTF 0.058** |
| LLM | Qwen3.5-2B 4-bit | Apache-2.0 | 1.7 GB | 3.25 tok/word on Hindi |
| TTS | Kokoro-82M ONNX `uint8f16` | Apache-2.0 | 114 MB | **RTF 0.341** |

Total on-disk for the offline stack: **≈2.3 GB**.

### The honest tension in this stack

The chosen LLM has the **third-worst tokenizer** of everything measured
(3.25 tok/word — 2.08× worse than `pragna-1b`). It was still chosen, because the
two models with better Hindi tokenizers each fail a harder constraint:
`sarvam-1` is non-commercial, and `Param-1` cannot be quantized, served or
fine-tuned by any tool in this stack. `pragna-1b` remains the one live
alternative — Apache-2.0, Llama architecture, 1.566 tok/word — and is a
1 B model whose conversational quality is unproven here. It is the first thing
to try if the latency gate misses on decode throughput.
