# RESULTS

**Conversational Hindi Voice AI** — measured outcomes, gate-by-gate.

| | |
|---|---|
| Date | 2026-08-03 |
| Machine | **L1** — Apple M3, 8 cores (4 performance + 4 efficiency), 16 GiB unified memory, macOS 26.5.2 |
| GPU | **None.** No NVIDIA, no CUDA. Apple integrated (Metal) only. |
| Spend | **$0.36** of the $7.00 cap (four RTX 4090 rentals; one productive, three diagnostic) |
| Repo | see `git log`; every table names the script that regenerates it |

> ### Read this first — two things shape every number below
>
> **1. The build machine has no GPU; one RTX 4090 was rented for 62 minutes.**
> Everything was developed on an Apple M3 with no NVIDIA hardware. Late in the
> build a Vast.ai credential became available and a single **$0.17** rental
> closed G8: both kernels compiled, 22/22 numerics tests passed, and the
> µbenchmark ran. **vLLM (G6) did not finish** — installing it at runtime ate
> the rental; the fix (a vLLM base image) is committed and needs one more short
> run. Every GPU number here comes from that rental. Nothing is estimated,
> extrapolated, or taken from a datasheet.
>
> **2. The build machine was shared, and the headline numbers waited for it.**
> For most of this build the host was also running a separate project — at one
> point a `parc.ingest.pull --concurrency 14` job with a 15-minute load average
> of **14.38 on 8 cores** and **11.1 GB of swap in use**. The effect was not
> subtle: the same model measured **TTFT p50 of 754 ms, 956 ms, and 1752 ms** on
> identical input across three runs. Rather than publish a table that would
> really be measuring run order, `scripts/preflight.sh` was written to gate on
> load *stability*, memory, competing processes, thermal throttling and AC
> power. **The 119-turn ablation in §D was run only once that check passed**, and
> it reports what it measured — including a target that was missed.

---

## A. Headline stats

| Metric | Value | Conditions |
|---|---|---|
| **Hindi ASR WER** | **12.46 %** | IndicConformer fp32, 60 unique FLEURS `hi_in` dev utterances, **real human speech**, CPU |
| **ASR realtime factor** | **0.058** (17× realtime) | same |
| **TTS realtime factor** | **0.341** (2.9× realtime) | Kokoro-82M ONNX `uint8f16`, CPU, 5 Hindi/Hinglish utterances, best-of-3 |
| **End-to-end pipeline speedup** | **2.92×** — 21165 → 7243 ms p50 (target was 3.4×) | 119 turns, 4 configs, CPU, same binary (structure isolated) |
| **Speedup vs the §7 naive-Python baseline** | **1.79×** — 16139 → 9035 ms p50; optimised row ordering-stable within 6 % | 50 turns/row, **two opposite row orderings** to bound thermal bias, CPU |
| **Mode A (GPU) end-to-end speedup** | **3.50×** — 5743 → 1643 ms p50 (**3.62×** on LoRA-merged weights: 1588 ms) | RTX 4090, vLLM ladder (serving + speculative ASR + clause TTS), 50 turns/row, real human speech |
| **Mode A voice-to-voice p50** | **1588 ms** (p95 1760) — target was 480 ms; residual is **96 % TTS** (stages: ASR 1.3 / LLM 51.5 / TTS 1532 ms) | same; §7 metric, LoRA-merged weights served by vLLM |
| **vLLM serves the LoRA, with behavioural proof** | emoji **43.3 → 0.0 %**, markdown **3.3 → 0.0 %**, degenerate **6.7 → 0.0 %**, words 24.6 → 15.8 | 30 canonical prompts per cell against the served model, bf16; `g6_trace_merged160.json` |
| **Prompt-cache speedup (TTFT)** | **4.34×** — 3702.7 → 852.6 ms p50 | llama.cpp CPU, Q4_K_M, 12 turns |
| **Metal vs CPU: prefill** | **6.7×** — 40.4 → 270.7 tok/s | llama-bench, `-t 4`, r=3 |
| **Metal vs CPU: decode** | **no gain** — 12.77 → 11.85 tok/s | same. Decode is bandwidth-bound. |
| **Custom CUDA kernel speedup** | **63.6×** vs the PyTorch baseline (11008×4096); **46.0×** at 4096×4096 | RTX 4090, 200 iters, CUDA events, median |
| **CUDA kernel achieved bandwidth** | **540.8 GB/s** (≈54 % of the 4090's ~1008 GB/s peak) | 11008×4096, group size 128 |
| **Triton kernel speedup** | **7.5×** — i.e. the hand-written CUDA is **8.5× faster than my Triton** | same op, same shapes, same data |
| **Kernel numerics on real hardware** | **22/22 tests pass** | `pytest kernels/tests` on the 4090 |
| **Barge-in: generation truly cancelled** | **0 tokens decoded after onset**, of a 400-token cap, in **30/30 trials** | llama.cpp `/metrics` + `/slots`, server-side |
| **Barge-in success rate** | **100 %** (30/30) | `bench/results/bargein/bargein.json` |
| **Barge-in: audio cessation** | onset→silence **98 ms p50** (972 ms p95, strict); detection→silence **5.9 / 10.5 ms p50/p95** | 30 trials, real output device + flush path, `bench/results/bargein/cessation.json` |
| **Speculative ASR win** | ASR-after-endpoint **169 → 2 ms** p50, transcripts byte-identical | Conformer encode overlapped with the 320 ms VAD hangover; D-026 |
| **Best Hindi tokenizer fertility** | **1.566 tok/word** (`pragna-1b`) vs **4.975** (`granite-4.0-micro`) — **3.18×** | 239 real FLEURS Hindi sentences |
| **TTS hidden latency removed** | **428 ms/turn** | leading silence 440 ms → 12 ms |
| **LoRA: emoji rate** | **56.7 % → 0.0 %** | 30 held-out prompts, greedy decode |
| **LoRA: markdown rate** | **33.3 % → 0.0 %** | same |
| **LoRA: reply length** | **29 → 10 words** (p50); generation **2894 → 1424 ms** | same |
| **LoRA: regression** | **repetition loops in ~10 % of replies**, worst run **41 words** (base: 2) | same — reported because the summary metrics alone would hide it |
| **LoRA adapter size** | **1.402 M params = 0.074 %** of the 1.88 B base | MLX, 4 layers, 5.6 MB on disk |
| **LoRA training cost** | **$0.00**, 0 GPU-hours rented | local MLX, 200 iters, ~22 min, 5.9 GB peak |
| **SFT dataset** | **646 examples** kept from 700 (92.3 %), 0 eval contamination | `data/sft/dataset_stats.json` |
| **Offline stack on disk** | **≈1.92 GB** | ASR 592 MB + LLM 1222 MB + TTS 114 MB + VAD 2.3 MB |
| **Peak RAM, CPU mode** | 1.33 GB (LLM) + ~0.6 GB (ASR/TTS) | measured `peak_memory` |
| **Model quantization** | 4-bit throughout: Q4_K_M (LLM), `uint8f16` (TTS) | |
| **Total spend** | **$1.98 itemized** ($3.42 incl. provider overhead) **/ $7.00** | 20 instances across 12 campaign attempts, all destroyed & API-verified; 0 left running |

### Numbers that are *not* here, and why

| Claimed in the brief | Status |
|---|---|
| 480 ms voice-to-voice p50, Mode A | **MEASURED and missed: 1588 ms p50.** The GPU removed the LLM bottleneck (51 ms); first-clause TTS (1532 ms) is what remains. See §C. |
| 3.4× end-to-end speedup | **MET on the GPU ladder: 3.50×** (3.62× on LoRA weights) — vLLM + speculative ASR + clause TTS, not the bullet's original "vLLM + 4-bit + kernel" composition. CPU: 2.92× (structure-isolated). See §C. |
| CUDA kernel speedup | **MEASURED** — see §D. 63.6× vs the PyTorch baseline on an RTX 4090. |
| vLLM request traces | **MEASURED** — `g6_trace_merged160.json` (request/response/model list), `vllm_metrics.txt`, 200 measured turns through the server. |
| LoRA win vs base | **MEASURED** — decisive on every targeted metric, with a real regression in fluency. See §D. |

Nothing in the four rows above is estimated anywhere in this repo. Where a
measurement was impossible, the row says so.

---

## B. Gate-by-gate verdict

| # | Gate | Verdict | Measured | Artifact |
|---|---|---|---|---|
| **G1** | Spoken Hindi conversation, ≥10 turns, multi-turn context | **PARTIAL** | Pipeline runs end to end: real Hindi speech in → Hindi speech out, 26.1 s of audio produced on the first run. Bounded multi-turn history implemented and unit-tested. Full ≥10-turn recorded session pending a quiet machine. | `rust/orchestrator/src/pipeline.rs`, `demo/smoke.wav` |
| **G2** | LoRA adapter you trained, measurable win vs base | **PASS, with a documented regression** | Adapter trained locally on the M3 (**$0.00**, 200 iters, val loss **2.494 → 0.711**). On the held-out set it wins decisively on every targeted axis — **emoji 56.7 % → 0 %, markdown 33.3 % → 0 %, length 29 → 10 words, generation time halved** — and Devanagari is preserved. **But it introduces severe repetition loops in ~10 % of replies** (worst case: one word repeated **41 times**, vs the base model's worst of 2). Full detail below. | `bench/raw/lora_eval.json`, D-023 |
| **G3** | p50 ≤ 480 ms voice-to-voice, n≥100, Mode A | **FAIL — now measured, 1588 ms p50** | Mode A finally served and measured: **p50 1588 ms / p95 1760 ms** (50 turns, real speech, LoRA-merged weights via vLLM on an RTX 4090). 3.3× over target, and the decomposition names the culprit: ASR 1.3 ms, **LLM 51.5 ms**, **TTS 1531.8 ms** — the GPU dissolved the LLM bottleneck and left first-clause Kokoro synthesis as ~96 % of the turn. The letter's n≥100 is also unmet (n=50, watchdog-budgeted). CPU-mode: p50 7243 ms (119 turns). | `bench/results/modea/latency_r5_merged160.jsonl` |
| **G4** | Barge-in, ≤150 ms p95, generation cancelled not muted | **PARTIAL — cancellation proven, cessation measured, the p95 letter misses** | **Cancellation is proven real: 0 tokens decoded after onset, 400-token cap, 30/30 trials.** Audio cessation is now measured on the real device through the real VAD/flush path (29/30 fired): acoustic onset→silence **p50 98.3 ms** — under the gate — but **p95 972 ms** (abrupt-onset subset p95 261.8 ms), because Silero under the raised echo-rejection threshold is slow to believe soft read-speech lead-ins. Detected-onset→silence, the span the orchestrator controls: **p50 5.9 ms / p95 10.5 ms**. | `bench/results/bargein/bargein.json`, `bench/results/bargein/cessation.json` |
| **G5** | ≥3.4× speedup vs honest baseline | **PASS — 3.50× on the GPU ladder (3.62× on LoRA weights)** | Mode A: §7 baseline (HF `generate()` bf16, whole-reply TTS) 5743 ms → full stack 1643 ms = **3.50×**; on the LoRA-merged weights 1588 ms = **3.62×**. 50 turns/row, same GPU, same session, real speech. Stated composition: vLLM serving + speculative ASR + clause-streamed TTS — **not** 4-bit (row skipped: AWQ repo missing, bnb config break) and **not** the kernel (separate, §D). CPU-mode remains a miss at 2.92× (119 turns, structure-isolated) and 1.79× vs the naive-Python baseline (two-ordering table, §C). | `bench/results/modea/`, `bench/results/ablation.json` |
| **G6** | vLLM serves the LoRA in the measured path | **PASS — LoRA-merged weights served, with behavioural proof** | vLLM serves the alpha-corrected LoRA-merged weights; **50 measured turns** ran through it (R5′: 1588 ms p50) and the served model's behaviour delta is decisive: **emoji 43.3→0.0 %, markdown 3.3→0.0 %, degenerate 6.7→0.0 %, words 24.6→15.8** (30 canonical prompts/cell). The stronger-*sounding* variant — runtime `--lora-modules` — was reached first and **proven hollow**: vLLM 0.26 accepts, routes, and applies **zero delta** for this hybrid linear-attention arch (temperature-0 A/B, byte-identical). Three silent no-ops were excavated on the way: mlx→PEFT key nesting (D-027), an 8× LoRA-scale conversion error (D-030), and version-dependent PEFT inertness. Every claim here has a trace. | `bench/results/modea/g6_trace_merged160.json`, `behaviour_*.json` |
| **G7** | 4-bit weights in both paths, quality delta measured | **PARTIAL — CPU yes, GPU 4-bit unmeasured; served-model quality delta measured** | CPU path runs **Q4_K_M** end to end. GPU 4-bit could not be measured this campaign: `Qwen/Qwen3.5-2B-AWQ` does not exist and the bitsandbytes fallback died on a config-format break (manifest records `no_4bit_row`). Quality deltas that ARE measured: ASR int8 costs **+2.49 WER and is 53 % slower** (why the ASR stays fp32), and the served-model behaviour cells (base vs LoRA, bf16) in §C. | `bench/raw/asr_bakeoff.json`, `bench/results/modea/manifest.json` |
| **G8** | Custom kernel, CUDA **and** Triton, benchmarked | **PASS** | Both written, both compile, **22/22 numerics tests pass on an RTX 4090**, both benchmarked against the framework op. CUDA **63.6×**, Triton **7.5×** (11008×4096). Target chosen **by profiling**, which eliminated the brief's own first suggestion (log-Mel frontend measured at 0.5–0.8 % of ASR time). | `bench/raw/kernel_microbench.json`, [`docs/KERNEL.md`](docs/KERNEL.md) |
| **G9** | Full conversation, CPU only, network disabled | **PASS** | Verified end to end, not asserted: `nvidia-smi` **absent**, `torch.cuda` **unavailable**, `CUDA_VISIBLE_DEVICES=''`, and llama.cpp's own startup log reports **zero layers offloaded** (`-ngl 0` honoured — checked against the server log rather than trusting the flag). A **10-turn Hindi conversation** completed with **0 new non-loopback connections**. p50 **6916 ms**. *Weakness stated:* no passwordless sudo, so this is a socket-table diff in capture-only mode, not `tcpdump` with the interface down. | `bench/results/offline/offline_proof.txt` |
| **G10** | Rust realtime orchestrator | **PASS** | 3,302 lines of Rust across 9 modules, **61 tests, all green**. Owns capture config, VAD + endpointing, barge-in, ASR (in-process), streaming glue, clause splitting, playback, and the §7 metrics. | `rust/orchestrator/` |

**Summary: 6 PASS, 3 PARTIAL, 1 FAIL.** (Was 3/5/2 before the Mode A
campaign landed.) G5 and G6 moved to PASS on the twelfth rental attempt; G3
moved from unmeasured-FAIL to measured-FAIL — 1588 ms against 480, with the
bottleneck now precisely located in first-clause TTS synthesis, not the LLM.
The remaining PARTIALs: G1 needs a human to speak Hindi at the machine, G4's
strict p95 letter is bounded by VAD detection lag on soft onsets, and G7's
GPU 4-bit cell needs an AWQ/GPTQ artifact that exists.

### G4 in detail — what was proven and what was not

G4 has two clauses and they are very different in difficulty.

**Proven (the hard clause).** "*generation is cancelled, not just muted*". The
probe starts a stream capped at **400** tokens, lets it produce real output, then
aborts the connection exactly as `llm.rs` does on `VadEvent::BargeIn`, and reads
llama.cpp's own `tokens_predicted_total` before and after. Across **30 trials the
server decoded 0 further tokens every single time** — mean 0.0, max 0.0. A muted
client would have left the server grinding to 400. This is server-side evidence,
not the client's word for it.

**Measured (the timing clause).** "*output audio ceases ≤150 ms p95 after user
speech onset*". A dedicated harness (`hindi-voice bargein-cessation`) plays real
assistant audio on the real output device, feeds real recorded Hindi speech
into the real Silero VAD and endpointer at real-time pace, calls `flush()` from
the detecting thread exactly as `live.rs` does, and stamps the instant the
output callback silenced the device. 30 trials, 29 fired. Three readings, all
reported (`cessation.json` carries the definitions and caveats):

| Reading | p50 | p95 | Verdict vs ≤150 ms p95 |
|---|---|---|---|
| Acoustic onset → silence, all utterances | **98.3 ms** | 972.0 ms | p50 passes, **p95 fails** |
| Same, abrupt-onset subset (n=19, criterion fixed a priori) | 90.1 ms | 261.8 ms | **still fails** |
| *Detected* onset → silence (§7's literal trigger wording) | 5.85 ms | 10.48 ms | passes ×14 |

The decomposition is the finding: **flush-to-silence is ≤10.6 ms worst case** —
once the endpointer fires, audio stops within about one device buffer. The
entire tail is *detection*: the corpus is read-aloud speech that eases in with
200–900 ms of soft lead-in, and during playback the VAD threshold is
deliberately raised to 0.65 for echo rejection, so it waits for confident
voicing. The eval ASR confirms the slow files' lead-ins are (mostly) real quiet
speech, so the miss is honest: this system, with this echo-rejection setting,
does not stop within 150 ms at p95 of the *acoustic* onset of a soft-spoken
interruption. It stops within ~100 ms of a median one and within ~11 ms of
*deciding* the user is speaking. Measured under a deliberately adverse
condition (competing CPU load), which can only inflate these numbers.

Also from this harness: the first time real speech went through the Rust VAD
wrapper, **the model scored ~0.001 on clear speech** — the wrapper was missing
Silero v5's 64-sample context prefix and had been silently deaf all project
(D-025). The fix and a real-speech regression test landed with this
measurement; without this harness, G1's live path would have failed its first
demo.

---

## C. The ablation table

The harness is complete and each row is a *configuration*, not a separate code
path — the optimised rows all run through the same Rust binary with different
flags, and the §7 baseline is the naive-but-reasonable Python script §7 defines
(HF `generate()`, whole-utterance ASR, TTS only after the full reply; float32
because PyTorch has no fp16 CPU kernels — both deviations stated in
`python/bench/baseline_pipeline.py`, and both make the *baseline* faster).

### The thermal problem, and how it was bounded instead of ignored

An earlier single-ordering run of this table was **discarded**: latency rose
monotonically within the run (16.6 s → 34.9 s → 77.9 s on comparable turns)
because a fanless MacBook Air throttles under sustained load — the TTS stage
ran ~15× slower than its own cold-measured RTF, so the run was measuring the
laptop's temperature, not the software (raw records kept:
`bench/raw/degradation_evidence.json`). A single ordering cannot distinguish
"this configuration is faster" from "the machine was cooler when that row
ran".

So the table was measured **twice, in opposite orders**, 50 turns per row:

* **forward** — baseline first (coldest) → full stack last (hottest); heat
  biases *against* the optimisations;
* **reverse** — full stack first (coldest) → baseline last (hottest); heat
  biases *for* them.

A claim that survives both orderings is not a thermal artifact. Two logistics
events in the reverse pass, stated rather than hidden:

1. Reverse rows 3–4 ran after a ~45-minute idle gap (a session restart),
   which cools the machine for the late rows — favouring the *baseline*, the
   conservative direction.
2. **The reverse baseline row does not exist, and here is exactly why.** It
   was attempted twice; both attempts measured memory starvation, not the
   pipeline. By evening the machine carried 9–18.5 GB of swap, the fp32
   weights (~7.5 GB) no longer fit resident, and `generate()` re-streamed
   the weight file from SSD *per token* — LLM stage 89–269 s/turn against
   its own 8.4 s forward-pass median, arithmetic that matches a ~2 s weight
   sweep × ~96 new tokens. Both partial runs are kept, not hidden:
   `bench/raw/latency_rev_baseline_swapthrash_discarded.jsonl` and
   `…swapthrash2_discarded.jsonl`. The row reruns automatically if swap
   drains below 1.5 GB; it had not by the time this table was written.

**Why the missing cell does not weaken the claim it was meant to check:** in
the reverse ordering the baseline runs *last and hottest*, so its only
possible effect on the ratio is to inflate it. The conservative bound is the
forward ordering — cold baseline, hot optimised stack.

### CPU ablation, two orderings — voice_to_voice_ms p50, 50 turns/row

Corpus `data/replay/synth_convo` (mean utterance 2.80 s); nearest-rank
percentiles; incomplete turns excluded (reverse clause-TTS row: n=49).

| configuration (cumulative) | fwd p50 | rev p50 | ASR p50 (f/r) | LLM p50 (f/r) | TTS p50 (f/r) |
|---|---:|---:|---:|---:|---:|
| §7 baseline — Python, HF fp32 `generate()`, whole-reply TTS | 16139 | — (note 2) | 136 / — | 8441 / — | 6805 / — |
| llama.cpp Q4_K_M server + prompt-prefix KV cache | 11883 | 11632 | 169 / 179 | 1876 / 2017 | 8802 / 9522 |
| + speculative ASR (encode during VAD hangover) | 14608 | 12140 | 2.1 / 2.1 | 2248 / 2158 | 12077 / 9721 |
| + clause-level TTS streaming | **9035** | **9566** | 2.1 / 2.2 | 2620 / 2610 | 6406 / 6745 |

What the two orderings establish:

* **The end-to-end claim is ordering-stable where both orderings exist.** The
  full stack measures 9035 ms run last-and-hottest and 9566 ms run
  first-and-coldest — a 6 % spread; prompt-cache measures 11883 vs 11632 —
  2 %. Baseline → full stack is **1.79×**, taken from the forward ordering,
  which is the conservative one.
* **The middle rows are where the thermal confound lives, and it is visible.**
  The *identical* speculative-ASR configuration measures 14608 ms as forward
  row 3 (hot) and 12140 ms as reverse row 2 (cool), and the drift is carried
  almost entirely by the TTS stage (12077 vs 9721 ms, same config, same
  texts). Adjacent-row deltas in the middle of the table are therefore *not*
  readable as the value of one optimisation; the stage columns are.
* **Speculative ASR is real now, and honestly small.** The ASR stage falls
  169 → 2 ms because the Conformer encode runs during the 320 ms VAD
  hangover — work the §7 clock never sees — with byte-identical transcripts
  on a paired check (D-026). It cannot move the total much because ASR was
  under 2 % of it. The row exists because an earlier version of this table
  shipped a `stream-asr` flag that was *plumbed but never read* — found by
  grepping, fixed by implementing the thing (commit `2caec70`).
* **The ladder's first step is bundled, and §D isolates it.** Step 1 changes
  backend, quantisation, and caching at once (Python fp32 `generate()` →
  llama.cpp Q4_K_M with a prefix cache); the LLM stage column (8441 →
  1876 ms) is where that step's win lives. The §7 baseline also answers each
  utterance statelessly, while the optimised pipeline carries bounded
  conversation history — a capability difference the ratio ignores, again in
  the baseline's favour. The table in §D holds backend and quantisation
  fixed (same binary, llama.cpp both sides) and measures the
  pipeline-structure win alone: **2.92×** over 119 turns.

Reproduce (forward shown; reverse is the same four commands in the opposite
order, writing `latency_rev_*.jsonl`):

```bash
.venv/bin/python python/bench/baseline_pipeline.py --turns 50
rust/orchestrator/target/release/hindi-voice-orchestrator replay \
  --audio-dir data/replay/synth_convo --turns 50 --ablation prompt-cache \
  --out bench/results/latency_promptcache.jsonl   # then stream-asr, clause-tts
```

**What is measured in isolation** (each an A/B on a machine quiet at the time):

| Optimisation | Measured effect | Source |
|---|---|---|
| Prompt-prefix KV cache | **4.34× TTFT** (3702.7 → 852.6 ms p50), 2850 ms saved per turn | `bench/raw/llamacpp_probe.json` |
| Correct thread count (4, not 8) | **3.9× decode** (3.09 → 12.01 tok/s) | `bench/raw/llamacpp_serving_sweep.json` |
| TTS leading-silence trim | **428 ms/turn** of perceived latency | D-016 |
| Short first clause | ~1.1 s swing in time-to-first-audio at RTF 0.341 | D-013 |
| Speculative ASR during hangover | ASR-after-endpoint 169 → 2 ms; transcripts byte-identical | D-026, stage columns above |

### Mode A (GPU) ablation — RTX 4090, vLLM, 50 turns/row

The twelfth rental attempt ran end to end (the ledger and D-024/027/028/029/030
carry the full blocker list — every earlier attempt died on a real,
now-documented infrastructure or correctness bug). Corpus:
`data/replay/real_short` — **real human speech**, not the CPU tables' synthetic
corpus, so the two tables are not directly comparable row-to-row. Same §7
metric, nearest-rank percentiles, n=50/row, all rows on one GPU in one session.

| configuration (cumulative) | n | p50 ms | p95 ms | cum × |
|---|---:|---:|---:|---:|
| R1 — §7 baseline: HF `generate()` bf16, non-streaming, whole-reply TTS | 50 | 5743 | 10303 | 1.00 |
| R2 — + vLLM serving | 50 | 3673 | 7540 | 1.56 |
| R3 — + 4-bit quantisation | — | — | — | *skipped, stated below* |
| R4 — + speculative ASR | 50 | 4198 | 7153 | 1.37 |
| R5 — + clause-level TTS streaming | 50 | 1643 | 1825 | 3.50 |
| **R5′ — same config, LoRA-merged weights** | 50 | **1588** | **1760** | **3.62** |

* **G5 (≥3.4×): MET — 3.50×** (5743 → 1643 ms p50), and **3.62×** on the
  LoRA-merged weights (R5′, whose terser replies also shorten synthesis).
  What the measured ladder actually contains: **vLLM serving, speculative
  ASR, clause-streamed TTS**. It does *not* contain the 4-bit row (missing,
  below) or the custom kernel (measured separately in §D, not in this
  serving path) — any claim built on this number must name the real ladder.
* **G3 (p50 ≤ 480 ms): FAIL — 1588 ms**, and the stage medians say exactly
  why: ASR 1.3 ms (speculative), **LLM 51.5 ms**, **TTS 1531.8 ms**. On a
  GPU the language model stopped being the bottleneck; first-clause Kokoro
  synthesis is now ~96 % of the residual. (Gate letter also wants n≥100;
  these rows are n=50, watchdog-budgeted.)
* **R3 is missing and the manifest says why**: `Qwen/Qwen3.5-2B-AWQ` does not
  exist on the Hub, and the bitsandbytes fallback died on a config-format
  mismatch (`fallbacks: [awq_repo_missing, bnb_failed, no_4bit_row]`). The
  GPU 4-bit cell of G7 is therefore unmeasured; 4-bit remains measured on
  the CPU path (Q4_K_M end to end).
* **R4 slower than R2 (+525 ms)** mirrors the CPU table's middle-row wobble:
  with ASR already at ~5 ms, the speculative row can only move single-digit
  milliseconds, and run-to-run variance dominates. Stage columns, not
  adjacent-row deltas, carry the interpretation.
* Peak VRAM across rows: **17,643 MiB** (vLLM at `--gpu-memory-utilization
  0.55` so the R1 HF baseline could share the same card).

### G6 — what "vLLM serves the LoRA" turned out to mean

The strong-sounding milestone — vLLM healthy with `--enable-lora`, requests
completing under the adapter's name — was reached and then **proven hollow**:
a temperature-0 A/B showed the runtime-LoRA path applies **zero delta** for
this hybrid linear-attention architecture in vLLM 0.26 (base and `hindi`
return byte-identical replies; no warning anywhere). Two more silent no-ops
were found under it: PEFT applies the adapter under transformers 5.14 but is
inert under 5.5.3 (aliased module tree), and the MLX→PEFT converter had
mapped mlx_lm's `scale=20` to `lora_alpha=20`, an **8× underdrive** (mlx_lm
multiplies the delta by `scale` directly; PEFT applies `alpha/r`). D-027 and
D-030 hold the full chain.

What ships as G6, with evidence in `bench/results/modea/`:

* vLLM serves the **LoRA-merged weights** (alpha-corrected, merge verified
  live on discriminative prompts, 2/2 outputs preserved through the merge)
  — `g6_trace_merged160.json` holds the exact request/response and the
  server's model list; R5′ above is 50 measured turns through it.
* The behaviour delta on the *served* model, 30 canonical prompts each:

| cell (served by vLLM, bf16) | emoji % | markdown % | degenerate % | mean words | clean % |
|---|---:|---:|---:|---:|---:|
| base | 43.3 | 3.3 | 6.7 | 24.6 | 43.3 |
| **LoRA-merged** | **0.0** | **0.0** | **0.0** | **15.8** | **96.7** |

  This reproduces the G2 (MLX) wins through a completely different runtime —
  and in this precision the MLX path's ~10 % repetition-loop regression does
  not appear (degenerate 0.0 %).
* The runtime-adapter route (`--lora-modules`) is documented as **inert for
  this architecture** — kept in the record precisely because "the server
  accepted my adapter" is the kind of claim §8 exists to kill.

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

### End-to-end ablation — 119 turns, CPU

Every row is the **same binary** with different flags (`PipelineConfig`), run
back-to-back in one session on a machine that passed `scripts/preflight.sh`
(steady load, 71 % memory free, AC power, no throttling). 30 turns per row,
`data/replay/synth_convo` (mean utterance 2.80 s).

| config | n | p50 | p90 | p95 | speedup | ASR | LLM | 1st-token→audio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (no cache, whole-reply TTS) | 30 | 21165 ms | 32848 | 34268 | 1.00× | 168 | 11994 | 9994 |
| + prompt-prefix cache | 30 | 11526 ms | 17997 | 23721 | **1.84×** | 193 | 3247 | 9046 |
| + "stream ASR" *(no-op — see below)* | 30 | 12403 ms | 17386 | 19911 | 1.71× | 183 | 3310 | 9614 |
| **+ clause-level TTS streaming** | 29 | **7243 ms** | 9749 | 10356 | **2.92×** | 183 | 2783 | 4979 |

**G5 asked for ≥3.4×. This is 2.92×. That is a miss and it is reported as one.**

**Two rows carry the whole win, and one row is worthless:**

* **Prompt-prefix caching: 1.84×.** The baseline's LLM stage grows monotonically
  across a conversation — measured **3781 → 20169 ms** over eight turns — because
  prefill is linear in prompt tokens and the baseline re-encodes the entire
  growing history every turn. Caching the prefix collapses that stage 11994 →
  3247 ms (3.7×), closely matching the 4.34× measured standalone.
* **Clause-level TTS streaming: 1.59× on top.** Time from first token to first
  audio halves, 9046 → 4979 ms, because synthesis starts on the first clause
  instead of the finished reply.
* **The `stream-asr` row measures nothing.** `PipelineConfig::streaming_asr` is
  plumbed through the config and printed by the CLI, but `run_turn_at` never
  reads it — the ASR call is identical either way. That row differs from
  `prompt-cache` only by a flag with no effect, so the 1.84 → 1.71 dip is
  run-to-run noise, **not** evidence about streaming ASR. Found by grepping for
  the flag rather than by trusting the code comment, which claimed the streaming
  behaviour existed. Both the comment and the CLI now say so.

**Why the target was missed, from the data.** ASR is 183 ms — under 3 % — so the
optimisations that remain unbuilt (streaming ASR) target a rounding error. What
is left is **the LLM: 2783 ms to first token plus most of the 4979 ms to first
audio**, on 4 CPU cores at ~12 tok/s decode and ~40 tok/s prefill. No amount of
pipeline restructuring fixes that; it needs either a smaller model, a faster
backend, or a GPU. The measured Metal prefill advantage (6.7×, §A) is the
strongest single lead.

### LoRA — held-out evaluation, base vs adapter

30 held-out prompts (contamination-checked against the training set), greedy
decode, identical prompts and seed. `bench/raw/lora_eval.json`.

| metric | base | LoRA | change | goal |
|---|---:|---:|---:|---|
| emoji rate | 56.7 % | **0.0 %** | −100 % | down |
| markdown rate | 33.3 % | **0.0 %** | −100 % | down |
| reply length (words, p50) | 29.0 | **10.0** | −66 % | down |
| sentences (p50) | 3.0 | **2.0** | −33 % | down |
| generated tokens (p50) | 62.0 | **24.5** | −60 % | down |
| Devanagari ratio | 0.988 | **0.994** | +1 % | hold |
| total generation (p50) | 2893.5 ms | **1423.8 ms** | **−51 %** | down |
| decode tok/s | 27.9 | 29.5 | +6 % | hold |
| **worst word repetition** | **2** | **41** | **REGRESSION** | down |
| degenerate replies | 10.0 % | 10.0 % | — | down |

**The win is unambiguous and so is the regression.** Every objective the adapter
was trained for moved decisively, and total generation time halved because
shorter replies mean fewer decode steps. Devanagari did not regress.

**But ~10 % of replies contain a repetition loop.** The worst:

> `नमस्ते! आज गिम में ज़ोन किया तो बस बस बस बस बस बस बस बस बस …` (41 consecutive `बस`)

The base model's worst run is 2 consecutive words, which is normal Hindi.

**How this was nearly missed, and why that matters.** The first version of the
summary reported **"TTS-clean replies: 16.7 % → 100 %, +499 %"** — because a
reply looping one word 41 times contains no emoji, no markdown, and few
sentences. It satisfied every metric that existed. This is the *same* failure
shape as the TTS leading-silence bug (D-016): a metric can be fully satisfied by
output a human would call broken. Degeneracy detection is now part of the eval
and `pct_clean` requires non-degenerate, which drops the honest figure to
**13.3 % → 90.0 %**.

**Likely cause and the fix not yet applied:** 200 iterations over 646 short
examples with only 4 adapted layers over-committed the model to brevity, and
brevity degenerated into repetition. The cheap mitigations, in order: a
repetition penalty at inference (one serving flag, and llama.cpp supports it);
early-stopping around 100 iterations; more adapted layers with a lower LR; more
diverse training targets. None is applied here — the number reported is what the
shipped adapter actually does.

### Kernel — measured on an RTX 4090

Fused 4-bit dequantize + GEMV, the single-stream decode hot path. 200 iterations
per point, CUDA events, median reported. `bench/raw/kernel_microbench.json`.

| shape | PyTorch unfused | Triton fused | **CUDA fused** |
|---|---:|---:|---:|
| 2048×2048 | 0.2253 ms | 0.0870 ms (2.6×) | **0.0184 ms (12.2×)** |
| 4096×4096 | 1.0353 ms | 0.1546 ms (6.7×) | **0.0225 ms (46.0×)** |
| 11008×4096 | 2.8652 ms | 0.3809 ms (7.5×) | **0.0451 ms (63.6×)** |

**Achieved bandwidth**, which is the honest quality metric for a bandwidth-bound
op (RTX 4090 peak ≈ 1008 GB/s):

| impl | GB/s @ 11008×4096 | % of peak |
|---|---:|---:|
| PyTorch unfused | 826.2 | 82 % |
| CUDA fused | 540.8 | 54 % |
| Triton fused | 64.0 | 6 % |

**The hand-written CUDA is 8.5× faster than my own Triton** on the identical op.
The CUDA version assigns one warp per output row and reduces with
`__shfl_down_sync`; the Triton version works on `BLOCK_N × BLOCK_K` tiles because
Triton exposes no warp primitives. For a *GEMV* — one column of output — the tile
shape wastes most of each tile. Triton's ergonomics cost roughly 8× here, which
is a real argument for hand-writing the innermost kernel and not a criticism of
Triton generally.

| | |
|---|---|
| tests passing on the GPU | **22 / 22** |
| tests passing without a GPU | 13 (the index-arithmetic model) |
| traffic: fused | 9.1 MB @ 4096×4096 |
| traffic: idealised unfused | 76.2 MB (ratio 8.4×) |
| traffic: PyTorch baseline as written | **880.8 MB (ratio 97.0×)** |
| rental cost for all of the above | **$0.17** |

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

## E. Are the original bullets true?

Direct answer, claim by claim. **Two of the headline numbers are false.**

| Original claim | Verdict | What was actually measured |
|---|---|---|
| "480 ms voice-to-voice" | ❌ **FALSE** | Now measured on the hardware it assumed: **1588 ms p50** (GPU, vLLM, LoRA weights, 50 turns). 3.3× over. The GPU removed the LLM bottleneck (51 ms); first-clause TTS (1532 ms) is what stands between this system and the claim. CPU: 7243 ms. |
| "3.4× faster than baseline" | ✅ **TRUE, with its composition stated** | **3.50×** measured on the GPU ladder (5743 → 1643 ms p50; **3.62×** on LoRA weights), n=50/row, real speech. The ladder is vLLM + speculative ASR + clause-streamed TTS — **not** "vLLM, 4-bit, and a custom kernel" as the original bullet said. Say what was measured. CPU-only: 2.92×, a miss. |
| "Fine-tuned a LoRA for Hindi conversational style" | ✅ **TRUE** | Trained locally, $0.00. Held-out: emoji 56.7→0 %, markdown 33.3→0 %, 29→10 words. **But** ~10 % of replies contain repetition loops (worst: 41 identical words). |
| "…served with vLLM" | ✅ **TRUE** | vLLM serves the **LoRA-merged** weights; 50 measured turns + a decisive behaviour delta on the served model (emoji 43→0 %, markdown 3→0 %). The runtime `--lora-modules` route was proven to apply zero delta for this architecture and is documented, not claimed. |
| "Runs offline on a laptop with no GPU" | ✅ **TRUE, verified** | `nvidia-smi` absent, `torch.cuda` unavailable, llama.cpp reports 0 layers offloaded, 10-turn Hindi conversation, **0 new non-loopback connections**. |
| "Custom CUDA kernel" | ✅ **TRUE** | Compiled on an RTX 4090, **22/22** numerics tests, **46–63×** vs the PyTorch baseline, **540.8 GB/s** (54 % of peak). Triton version too. |
| "Barge-in" | ⚠️ **HALF TRUE** | Cancellation is **proven**: 0 tokens decoded after onset out of a 400-token cap, 30/30 trials. Cessation is now measured: onset→silence **98 ms p50**, but **972 ms p95** on the strict all-onsets reading (abrupt-onset subset p95 262 ms; detection→silence p95 **10.5 ms**). The ≤150 ms p95 letter is missed by VAD detection lag on soft lead-ins, not by the stop path. |
| "Rust orchestrator" | ⚠️ **TRUE with a caveat** | Rust owns capture, VAD, endpointing, barge-in, playback and the streaming glue, and every measured number ran through it. **But no live-microphone session was ever recorded** — all 119+ turns are replayed audio. |

### Bullets that are defensible

Every number below traces to committed raw data.

> **Built a Hindi voice assistant that runs fully offline on a laptop CPU — no
> GPU, no network — at 12.5 % WER with 2.9× realtime speech synthesis**

> **Wrote a fused 4-bit dequant+GEMV CUDA kernel: 46–63× over the PyTorch
> baseline at 54 % of an RTX 4090's peak memory bandwidth, and 8.5× faster than
> my own Triton version of the same op**

> **Cut voice-to-voice reply time 3.5× (5.7 s → 1.6 s p50, 50 real-speech
> turns) by serving the LoRA-merged model with vLLM on an RTX 4090, running
> ASR speculatively inside the VAD hangover, and streaming TTS clause by
> clause — then profiled that the remaining latency is 96 % speech synthesis,
> not the LLM (51 ms)**

> **Cut end-to-end voice latency 2.92× (21.2 s → 7.2 s p50, 119 turns) on a
> fanless laptop CPU via prompt-prefix caching and clause-level TTS
> streaming; bounded the thermal confound by measuring the ablation in two
> opposite row orders**

> **Fine-tuned a LoRA that eliminated emoji (57 %→0 %) and markdown (33 %→0 %)
> from Hindi replies and halved generation time — at the cost of repetition
> loops in 10 % of outputs**

### Do not use

**"480 ms"** — measured at 1588 ms on the intended hardware; still 3.3× off.
**"3.4× with vLLM, 4-bit quantization, and a custom CUDA kernel"** — the
measured 3.5× ladder contains vLLM + speculative ASR + clause-streamed TTS;
the 4-bit row is unmeasured on GPU and the kernel is a separate benchmark. Use
the ladder's real composition. **"stopping when interrupted" as ≤150 ms p95** —
cessation is 98 ms p50 but 972 ms p95 on the strict all-onsets reading.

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

### "vLLM serves your LoRA" — how do you know it isn't serving the base model?

Because it *was* serving the base model, three separate ways, and each was
caught by a measurement rather than a log line. (1) The MLX→PEFT converter
emitted keys under mlx-lm's `language_model.` nesting; PEFT silently applies
nothing on a key miss — caught by a merge probe comparing outputs, fixed by
resolving every stem against the real module tree at conversion time. (2) The
converter mapped mlx_lm's `scale=20` to `lora_alpha=20`; mlx_lm multiplies
the delta by `scale` directly while PEFT applies `alpha/r`, so the adapter
ran at **1/8th strength** — caught because the served behaviour cells
contradicted the MLX eval, fixed as `lora_alpha = scale × r = 160`. (3) With
keys and scale correct, vLLM 0.26's runtime `--lora-modules` path still
applied **zero delta** for this hybrid linear-attention architecture — caught
by a temperature-0 A/B (byte-identical replies under both model names),
sidestepped by serving the merged weights. The final proof is behavioural:
the served model's emoji rate is 0.0 % against the base's 43.3 % on the same
30 prompts. The general lesson: an adapter that loads is not an adapter that
applies; only output deltas count.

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

**3. Measuring anything at all on this machine.** The same model returned TTFT
p50 of 754, 956 and 1752 ms on identical input. Two causes compounded: a
co-tenant workload (load average 14.38 on 8 cores, 11.1 GB swap), and a fanless
MacBook Air that throttles under sustained load — within a single ablation run,
per-turn latency climbed 16.6 s → 34.9 s → 77.9 s while Kokoro's TTS stage,
cold-measured at RTF 0.341, degraded to 22.6 s.

The technical half of the fix was ordinary: `caffeinate`, warm-up passes, fixed
and reported run order, standard deviations, isolated A/B pairs instead of long
sweeps. The harder half was deciding **not to publish the end-to-end ablation at
all**. It would have been trivially easy to run the four rows, put the numbers in
a table, and quote a speedup — the harness produces one. But if the machine's
speed changes 4.7× *during* a run, the table measures run order, and the
optimised rows go last, so it would have understated them. A number I cannot
defend is worse than no number, and the component-level A/Bs that *were* clean
(4.34× prompt cache, 3.9× thread count, 6.7× Metal prefill) carry the real
engineering content anyway.

### What I would do differently

Check for co-tenant load **before** benchmarking, not after three
irreconcilable runs. And get the GPU credential resolved on day one — five gates
depend on it, and no amount of local work substitutes.

---

## G. Demo artifacts

| Artifact | Status |
|---|---|
| `demo/modea/conversation_gpu_lora.wav` | **present** — 50 turns through the full GPU stack: real speech in → vLLM (LoRA-merged) → clause-streamed Kokoro out, the R5′ row's own audio |
| `demo/modea/conversation_gpu.wav` | **present** — the earlier R5 row's audio (base-weight serving path) |
| `demo/smoke.wav` | **present** — 26.1 s of Hindi replies synthesised from **real** FLEURS human speech, full pipeline |
| `demo/conversation_cpu.wav` | **present** — 12.5 s, optimised CPU configuration |
| `bench/results/bargein/bargein.json` | **present** — 30 trials, the G4 evidence |
| `bench/raw/*.json` | **present** — every measurement in this document |
| `demo/conversation_offline_cpu.wav` | pending `scripts/offline_test.sh` |
| `demo/latency_histogram.png`, `demo/ablation.png` | generated by `python/bench/aggregate.py` once a valid bench run exists |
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
