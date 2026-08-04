# DECISIONS

Every non-obvious choice, the alternatives considered, and why. Newest phase at
the bottom. This is where the interview answers come from, so each entry states
what would change the decision.

---

## D-001 — Python 3.11, not the system 3.13
**Phase:** P0
**Chose:** Homebrew `python3.11` in a repo-local `.venv`.
**Alternatives:** the machine's default `python3.13` (Anaconda), or `python3.14`.
**Why:** The ML stack this build depends on — `mlx-lm`, `peft`, `onnxruntime`,
`llama-cpp-python` bindings — has its widest wheel coverage on 3.11. Choosing
3.13 trades a nonzero chance of source-building a package (slow, and on a
12 GB-free disk, risky) for zero upside. Also keeps the build out of the user's
conda base env entirely.
**Would change if:** a chosen component ships 3.11-incompatible wheels only.

---

## D-002 — All model downloads redirected into the repo (`HF_HOME=./models/hf`)
**Phase:** P0
**Chose:** `env.sh` pins `HF_HOME` inside the repo.
**Alternatives:** default `~/.cache/huggingface`.
**Why:** This machine has **12.4 GB free on a 95%-full disk**. Disk is a live
constraint on this build, not a footnote. Keeping every weight inside the repo
makes `du -sh models/` an honest answer to "how much disk does this need", makes
`make clean-models` actually reclaim it, and prevents silently filling the user's
home directory with multi-GB artifacts that outlive the project.

---

## D-003 — GPU work is blocked on a credential; the build does not stop for it
**Phase:** P0
**Chose:** Proceed with every non-GPU phase locally; write the GPU code so it is
runnable on first contact with a rented instance; track the block in `BLOCKED.md`.
**Alternatives:** (a) halt the whole build per a literal reading of §4.1;
(b) fake/estimate GPU numbers; (c) claim Metal is "close enough" to CUDA.
**Why:** (b) violates §8 outright and is the single worst outcome for a résumé
claim. (c) is dishonest labelling — a Metal kernel is not a CUDA kernel and G8
names CUDA specifically. (a) forfeits an enormous amount of deliverable work:
G1, G2, G4, G9, G10 and a genuine, measurable CPU speedup are all reachable with
zero dollars and zero credentials. So: partial block, full local delivery.
**Would change if:** `VAST_API_KEY` or `RUNPOD_API_KEY` appears in the env.

---

## D-004 — LoRA trains locally on MLX against a 4-bit base, not on a rented 4090
**Phase:** P0 (planning), executed in P4
**Chose:** Apple MLX + `mlx-lm` LoRA on the M3, with a 4-bit-quantized base model.
**Alternatives:** Unsloth/TRL/Axolotl on a rented RTX 4090 (§5's assumption);
PyTorch MPS + PEFT locally.
**Why three ways:**
1. *Cost.* §5 budgeted 2–5 GPU-hours (~$0.70–1.75) for this. MLX makes it $0.00
   and removes the project's largest single line item.
2. *It unblocks G2 while BLOCK-1 is open.* G2 requires an adapter **I trained**;
   it does not require it to have been trained on rented hardware. Training
   locally converts a blocked gate into a passing one.
3. *Disk.* A 4 B model in bf16 is ~8 GB and would not fit alongside the toolchain
   in 12.4 GB. MLX trains LoRA on top of a 4-bit base (~2 GB), which fits.
   PyTorch-MPS + PEFT would want the bf16 weights.
**Cost of the choice:** MLX adapters are MLX-format, so they need an explicit
conversion step to (a) GGUF for the llama.cpp path and (b) PEFT/safetensors for
the vLLM path. That conversion is real work and is tracked as part of P4 rather
than hand-waved.
**Would change if:** MLX LoRA quality lands materially below a PEFT reference on
the held-out eval — in which case the fallback is PEFT on a rented instance, and
the cost goes back into the ledger.

---

## D-005 — Rust toolchain via Homebrew `rustup`, PATH pinned in `env.sh`
**Phase:** P0
**Chose:** `brew install rustup` → `rustup default stable` (1.97.1).
**Gotcha worth recording:** Homebrew's `rustup` formula puts the `cargo`/`rustc`
shims in `/opt/homebrew/opt/rustup/bin`, **not** the `~/.cargo/bin` that the
upstream `rustup-init` installer uses and that every tutorial assumes.
`~/.cargo/bin` does not exist on this machine. Anything shelling out to `cargo`
— the Makefile, CI, a subprocess from Python — must put that Homebrew path on
`PATH` first. `env.sh` is the single place that happens.

---

## D-006 — Sequential, delete-after-measure bake-off
**Phase:** P1
**Chose:** Download one candidate model, measure it, record raw output, delete it,
move to the next. Never hold two candidates on disk simultaneously.
**Alternatives:** download all candidates, benchmark them side by side.
**Why:** Three 4 B GGUF candidates at Q4_K_M are ~2.4 GB each — 7.2 GB against
~10 GB of usable headroom, before counting the ASR and TTS candidates, the Rust
`target/` directory, and the fp16 baseline weights. Side-by-side does not fit.
**Cost of the choice:** Re-measuring a candidate means re-downloading it. So every
bake-off script writes its raw per-candidate JSON to `bench/raw/` immediately and
treats those files as the durable record — the measurement survives even though
the weights do not.

---

## D-007 — Tokenizer fertility measured *before* any weights were downloaded
**Phase:** P1
**Chose:** Rank the LLM shortlist on Hindi tokenizer fertility first (tokenizers
are ~10 MB), and only then download weights (~2 GB each) for survivors.
**Why:** Two reasons, one practical and one substantive.
*Practical:* on 8 GB of headroom, downloading seven candidates' weights to find
out which is good is not possible. Tokenizers cost nothing.
*Substantive:* fertility is a first-order latency term that most people never
measure. A Hindi reply of fixed spoken length costs `words × tokens_per_word`
decode steps. Measured on 239 real FLEURS Hindi sentences:

| model | vocab | tok/word (hi) | tok/word (Hinglish) | vs best |
|---|---|---|---|---|
| soketlabs/pragna-1b | 67,991 | **1.566** | 1.573 | 1.00x |
| bharatgenai/Param-1-2.9B-Instruct | 256,011 | 1.643 | **1.258** | 1.05x |
| HuggingFaceTB/SmolLM3-3B | 128,256 | 2.641 | 1.831 | 1.69x |
| Qwen/Qwen3.5-4B | 248,077 | 3.253 | 2.225 | 2.08x |
| Qwen/Qwen3-4B-Instruct-2507 | 151,669 | 4.677 | 3.022 | 2.99x |
| ibm-granite/granite-4.0-micro | 100,352 | 4.975 | 3.281 | 3.18x |

granite-4.0-micro needs **3.18x more decode steps than pragna-1b to say the same
Hindi sentence.** At equal tokens/sec that is a 3.18x latency penalty caused by
nothing but the vocabulary. Round-trip fidelity was verified at 0.000 mismatch
for every tokenizer, so this is a real efficiency gap and not an encoding
artifact. Raw: `bench/raw/tokenizer_fertility.json`.

---

## D-008 — sarvam-1 excluded despite the best fertility of anything measured
**Phase:** P1
**Chose:** Exclude `sarvamai/sarvam-1` from selection; keep its measurement as a
reference row.
**Why:** It scores 1.260 tok/word — the best of any model tested, and 3.95x
better than granite. But its HF card declares no license tag, and the repo's
`LICENSE.md` is a **Sarvam non-commercial license**. §3 asks for MIT / Apache-2.0
/ CC0 / CC-BY and for every license to be recorded. Shipping a résumé artifact on
non-commercial weights is a liability that a 1.05x fertility edge does not buy
off. Recorded in `LICENSES.md` under deliberate exclusions.
**Worth noting:** the blank license *tag* would have let this slip through if I
had trusted the Hub metadata instead of opening `LICENSE.md`. Licenses in this
build are verified from the repo, not from the tag.

---

## D-009 — Param-1-2.9B-Instruct rejected on ecosystem grounds, not quality
**Phase:** P1
**Chose:** Do not build on `bharatgenai/Param-1-2.9B-Instruct`.
**Why this hurt:** It is the strongest candidate on paper — Apache-2.0,
Indic-specialised, *already instruction-tuned*, 2.9 B, 1.643 tok/word on Hindi
and the **best Hinglish fertility measured (1.258)**. Rejecting it cost real
quality.
**The blocker:** its `config.json` declares `model_type: parambharatgen` with an
`auto_map` to custom modelling code (`ParamBharatGenForCausalLM`). That means:
- **llama.cpp does not support the architecture** and no GGUF exists anywhere on
  the Hub — so Mode B (G9, the offline CPU claim) would be dead on arrival.
- **MLX-LM does not support it** — so the free local LoRA training path (D-004,
  and therefore G2) would be dead too.
- **vLLM does not support it** without writing a model plugin — so G6 as well.
Adopting it would mean writing a new architecture backend for llama.cpp *and*
MLX before a single word of Hindi came out of a speaker. That is a multi-day
detour that jeopardises five gates to improve one.
**The lesson worth keeping:** for a model to be usable in a *deployed* pipeline,
architecture-compatibility with the serving stack is a hard gate that outranks
benchmark quality. A model you cannot quantize, serve, or fine-tune is a model
you cannot ship.

---

## D-010 — SmolLM3-3B deprioritised: Hindi is not a supported language
**Phase:** P1
**Chose:** Drop SmolLM3-3B from the shortlist.
**Why:** Its fertility (2.641) looked like the best of the mainstream models, and
it has first-class llama.cpp *and* MLX support. But its model card declares
support for **en, fr, es, it, pt, zh, ar, ru — Hindi is absent.** Good
Devanagari tokenization is not the same as Hindi competence; the tokenizer is
inherited from Llama-3's 128k vocab, which encodes Devanagari reasonably while
the model was never trained to *speak* it. Selecting on fertility alone would
have picked a model that cannot hold the conversation G1 requires.
**Kept as a warning:** stage-1 metrics rank candidates, they do not choose them.

---

## D-011 — Disk exhaustion, and the working-set discipline it forced
**Phase:** P1
**What happened:** The volume hit **0 bytes free** mid-bake-off and the failure
surfaced as `ENOSPC` from an unrelated process, not from the downloader. The
build machine started at 12.4 GB free on a 95%-full disk; the venv took 1.8 GB,
FLEURS 158 MB, and two MLX models 4.6 GB.
**Fixed by:** reclaiming the pip and Homebrew caches (2.1 GB, both regenerable),
then enforcing the delete-after-measure rule from D-006 rather than treating it
as advisory.
**Standing rule now:** never hold more than one LLM candidate's weights at a
time; `make space` before any download; raw measurements land in `bench/raw/`
*before* the weights are deleted, so a measurement is never lost with its model.
**Why this is in the decision log:** it directly shaped model selection. On this
machine "does it fit on disk alongside the toolchain" is a real selection
criterion, and a 4 B model at 2.9 GB competes for space with the Rust build
directory and llama.cpp.
**Update (same day):** the user freed ~31 GB, taking headroom to 35.5 GB. The
delete-after-measure rule is relaxed from *mandatory* to *default*. Decisions
D-006 through D-009 were already made under the constraint and are **not**
revisited — D-009's rejection of Param-1 was on architecture-compatibility
grounds, which disk space does not change.

---

## D-012 — TTS: Kokoro-82M ONNX, `model_uint8f16` variant
**Phase:** P1
**Chose:** `onnx-community/Kokoro-82M-v1.0-ONNX`, `model_uint8f16.onnx`, voice
`hf_alpha`, via ONNX Runtime CPU.
**Alternatives eliminated before measurement:**
- `ai4bharat/indic-parler-tts` — **gated** (needs `HF_TOKEN`, unset) *and*
  3.7 GB *and* an 880 M-parameter autoregressive model. Any one of those is
  disqualifying for a credential-free, offline, realtime CPU pipeline.
- Piper — no Hindi voice published on the Hub.
So the real question was *which Kokoro quantization*, measured on 5 Hindi and
Hinglish utterances, best-of-3 runs, CPU only:

| variant | size MB | RTF mean | RTF max | × realtime |
|---|---|---|---|---|
| **model_uint8f16** | **114.2** | **0.341** | 0.364 | **2.9×** |
| model_fp16 | 163.2 | 0.361 | 0.400 | 2.8× |
| model_q8f16 | 86.0 | 0.615 | 0.649 | 1.6× |

**The counter-intuitive result worth keeping:** `model_q8f16` is the *smallest*
file (86 MB, 47% smaller than fp16) and is **1.8× slower**. Smaller weights did
not mean faster inference. ONNX Runtime's int8 paths on aarch64 fall back to
kernels that are markedly less optimised than the fp16 ones, and the
dequantisation overhead exceeds the memory-bandwidth saving for a model this
small. This is precisely why §11 says measure instead of assuming — the "obvious"
pick on size would have cost 1.8× on the metric that matters.
`uint8f16` wins because it quantises only the parts that stay on fast kernels.
Raw: `bench/raw/tts_bakeoff.json`, audio: `bench/tts_samples/`.
**Defect found and carried forward:** the Hinglish sample peaks at **1.258**
(fp16) — i.e. it clips. The playback path applies a soft limiter rather than
letting the DAC hard-clip.

---

## D-013 — The first clause is cut short on purpose; later clauses are not
**Phase:** P1/P2
**Chose:** Two different clause-length policies in one splitter —
`first_clause_min_chars = 4 / max = 32`, then `min_chars = 12 / max = 140`.
**Why:** Kokoro is not a streaming vocoder. It synthesises a whole clause in one
forward pass, so `tts_first_chunk` is the *entire* synthesis time of clause #1.
At the measured RTF of 0.341:

| first clause | audio | synthesis wall-clock |
|---|---|---|
| full sentence (~4.0 s) | 4.0 s | ~1360 ms |
| short opener (~0.8 s) | 0.8 s | ~270 ms |

That is a ~1.1 s swing in time-to-first-audio from one constant, against a
480 ms total budget. Every clause *after* the first is synthesised while the
previous one is playing, so at RTF < 1 they are effectively free — which is why
they get the longer, prosody-friendly limits instead.
**Cost:** a slightly abrupt first phrase. Judged worth it: the alternative is
over a second of silence, which users read as "it didn't hear me."
`ClauseConfig::without_short_first_clause()` exists so the ablation table can
price this decision rather than assert it.

---

## D-014 — Streaming splitters must defer on '.', but not on danda
**Phase:** P2
**What happened:** A unit test fed the splitter one character at a time and
caught a bug that whole-string testing never would: with `"तापमान 36."` in the
buffer, `.` is the final character, so the "is the next char whitespace?"
lookahead saw end-of-buffer and split, producing `"तापमान 36."` + `"6 …"`. The
decimal was torn in half.
**Fix:** when `.` is the last character, emit nothing and re-decide when the next
token arrives; `finish()` flushes it if the stream really ended there.
**Why it is not applied to `।`:** danda, `॥`, `?` and `!` are unambiguous
terminators. Deferring them too would cost one extra token of latency (~40 ms at
the measured 22 tok/s) on *every Hindi sentence* to solve a problem only Latin
`.` has. So the ambiguous case defers and the common case stays instant.
**Lesson:** test streaming components at every chunk boundary, including
one-character chunks. The bug is invisible to a test that pushes the whole
string at once.

---

## D-015 — Thinking mode is disabled, and that is a latency decision
**Phase:** P2
**What happened:** The first Hindi request to the llama.cpp server returned an
**empty** `content` field after generating 80 tokens. Qwen3.5 defaults to a
reasoning mode: it emits a `reasoning_content` block first, and the reply had hit
the token cap while still thinking.
**Chose:** `chat_template_kwargs: {"enable_thinking": false}` on every request.
**Why it matters more than it looks:** in a voice loop the user hears nothing
until the first *speakable* token. Reasoning tokens are pure added silence —
hundreds of tokens at 12 tok/s is tens of seconds of dead air before a word.
The client additionally parses `reasoning_content` and **discards** it, so it can
never be credited as time-to-first-token even if some future model emits it
anyway. Crediting it would make TTFT measure something the user never hears.

---

## D-016 — Trimming TTS silence: a latency bug the metric could not see
**Phase:** P2
**What happened:** Synthesising `"नमस्ते!"` returned **1675 ms** of audio
containing **836 ms** of speech — **440 ms of leading silence** and 399 ms
trailing. Kokoro pads every utterance.
**Why this is the dangerous kind of bug:** §7 defines the stop timestamp as
*"the first audio sample of the reply is handed to the output device."* **A
silent sample satisfies that definition perfectly.** `voice_to_voice_ms` would
have scored 440 ms better than the moment the user actually heard the assistant
start talking — a metric passing while the experience it stands for did not.
Nothing in the harness would have flagged it.
**Chose:** trim to the first/last sample above 2 % of peak, keeping 12 ms
pre-roll and 45 ms post-roll so the attack transient and natural decay survive
(cutting exactly at threshold produces an audible click).
**Measured after:** `"नमस्ते!"` → 893 ms audio, 12 ms leading silence. **428 ms
of real perceived latency removed per turn**, and it also removes ~840 ms of dead
air at every clause boundary in a multi-clause reply.
**The general lesson:** a metric can be satisfied by something the user would
call broken. Worth checking what the *stop condition* physically corresponds to,
not just that the clock stopped.

---

## D-017 — ASR runs in-process in Rust; TTS is a sidecar
**Phase:** P2
**Chose:** Port the log-Mel frontend and CTC decode to Rust and run
IndicConformer in-process via `ort`; run Kokoro behind a local HTTP service.
**Why the asymmetry is principled, not convenience:**
- **ASR sits between the VAD endpoint and the LLM request**, so every
  millisecond lands directly in `voice_to_voice_ms`. An IPC hop plus a second
  serialisation of the audio buffer would be pure added latency on the exact
  metric being judged.
- **TTS's blocker is grapheme-to-phoneme.** Kokoro's ONNX graph consumes phoneme
  ids, and its front end is espeak-ng driven through `misaki`. A Rust
  reimplementation would have to match `misaki` *exactly* or the audio changes —
  at which point the measured RTF describes a system nobody ships. That is a
  large, high-risk piece of work for no latency gain, because TTS is downstream
  of the first-audio timestamp for every clause after the first.
**Cost, stated rather than hidden:** one loopback POST per clause. The
orchestrator times it inside `stage_tts_ms` like any other work, and the service
returns `X-Synth-Ms` so model time and transport time stay separable.
**Verification that the port is faithful:** the Rust filterbank is pinned by test
to the Python implementation's total (2.5583), and that implementation was
verified against librosa to 1.9e-9. The two cannot drift without a test failing.

---

## D-018 — `--mask-prompt` silently trained on nothing
**Phase:** P4
**What happened:** A 50-minute LoRA run reported, from iteration 10 onward:

```
Iter 140: Train loss 0.000, Tokens/sec 0.000, Trained Tokens 0, Peak mem 19.739 GB
```

**Train loss exactly 0.000 and Trained Tokens 0.** The run completed, wrote
checkpoints at iterations 50 and 100, and produced an `adapters.safetensors`
that had learned nothing at all. Nothing errored. Had the log not been read
line-by-line, a null adapter would have gone into the eval and "no measurable
win vs base" would have been reported as a *model* result rather than a *bug*.

**Cause:** `--mask-prompt` masks every token up to the assistant turn so the loss
is computed only on the reply. With this dataset's `{"messages": [...]}` records
— which carry a **system** turn — the masking consumed the entire sequence,
leaving zero unmasked tokens per example. The optimiser then had no gradient
signal, and `mlx_lm` reports that as a clean zero rather than an error.

**Fix:** drop `--mask-prompt` and train on the full formatted sequence. For a
style-transfer objective (shorter replies, no emoji, no markdown) this is
perfectly adequate — the target behaviour is in the assistant turn, and the
system/user turns are identical across examples so they contribute almost no
gradient.

**Verified before committing another hour:** a deliberate 12-iteration probe run
with the flag removed:

```
Iter 4: Train loss 1.489, Tokens/sec 39.688, Trained Tokens 1559, Peak mem 5.857 GB
```

Non-zero loss, non-zero trained tokens — and **peak memory fell from 19.7 GB to
5.9 GB**, which on a 16 GB machine is the difference between running and
thrashing. The earlier run's 872-second validation pass was swap, not compute.

**Two lessons worth keeping:**
1. *A metric reading exactly 0.000 is a bug signal, not a good result.* Loss
   that low that fast is not convergence.
2. *Probe before committing wall-clock.* A 90-second run with the flag toggled
   would have caught this before the first 50-minute run, let alone the second.

---

## D-019 — Benchmarking on a machine that is not yours alone
**Phase:** P2–P4
**What happened:** Identical input to an identical model produced TTFT p50 of
**754 ms, 956 ms, and 1752 ms** across three runs. Investigation found the host
running a *separate project's* workload — a `uvicorn` server and a
`parc.ingest.pull --concurrency 14` ingestion job — with a 15-minute load average
of **14.38 on 8 cores** and **11.1 GB of swap in use**. At one point this build's
own training process sat in uninterruptible I/O wait with an RSS of **2 MB**:
entirely swapped out.
**Chose:** (a) `caffeinate -i` on every timed run; (b) warm-up passes so model
load and ORT graph setup are never charged to turn 1; (c) fixed row order,
reported, since a later row runs on a hotter machine and that biases *against*
the optimised configurations which come last; (d) report standard deviations;
and (e) **refuse to publish numbers taken under known contention** — `RESULTS.md`
marks those rows `CONTENDED` rather than quoting them.
**Why (e) matters most:** a 2.3× spread from background load is not a
measurement, and §8 is explicit that a number I cannot defend is worse than no
number. The temptation is to quote the fastest of three runs; that is exactly
the thing that falls apart in an interview.
**Would change if:** the machine were quiet. The harness is unchanged and
`scripts/run_bench.sh` reproduces every row in one session.

---

## D-020 — Renting a GPU found bugs that were unreachable locally
**Phase:** P6 (executed once a credential appeared)
**What happened:** One 62-minute RTX 4090 rental at **$0.17** moved G8 from
PARTIAL to PASS. It immediately surfaced two defects that **no amount of
host-side testing could have caught**, because both are compile-time and neither
compiler exists on macOS:

1. **CUDA.** `torch/extension.h` does not pull in the CUDA stream API, so
   `at::cuda::getCurrentCUDAStream()` was undefined. Needed explicit
   `<c10/cuda/CUDAStream.h>` and `<ATen/cuda/CUDAContext.h>`.
2. **Triton.** The JIT cannot close over plain Python globals —
   `NameError: Cannot access global variable PACK_FACTOR from within @jit'ed
   function`. It had to become a `tl.constexpr` kernel parameter. This is valid
   Python that imports and type-checks fine; it fails only when Triton lowers
   the kernel.

**What this says about the Tier-1 strategy (D-earlier, `docs/KERNEL.md`).** The
NumPy model of the kernel's index arithmetic was genuinely valuable — every one
of those 13 tests passed unchanged on the GPU, so the *semantics* were right
first time. But it verified the algorithm, not the *binding*. Those are separate
risks and only one of them can be tested without hardware. Worth saying plainly:
"13 tests pass without a GPU" was true and useful, and was never evidence the
code would compile.

---

## D-021 — The traffic-ceiling guard fired, and the guard was wrong
**Phase:** P6
**What happened:** `kernels/bench.py` flagged the CUDA kernel's measured 46×
speedup as impossible against an 8.39× "traffic ceiling", printing *"the
benchmark is wrong, not the kernel."*

**It was neither.** The **model** was wrong. `memory_traffic_bytes()` costed an
*idealised* unfused path — dequantize once to fp16, then GEMV, 76.2 MB for a
4096×4096 layer. But the actual baseline, `dequant_gemv_unfused()`, is a chain
of PyTorch elementwise ops, each materialising a full `[N, K]` fp32 intermediate:
shift → mask → cast → gather zeros → gather scales → subtract → multiply →
matmul. That is **880.8 MB**, about 12× more.

**The evidence was already in the output.** The unfused row achieved
**826–977 GB/s**, i.e. **82–97 % of the RTX 4090's ~1008 GB/s peak.** It was
bandwidth-bound the whole time; it was just moving far more bytes than modelled.
A second bug hid this: the benchmark computed every row's GB/s from
`fused_bytes`, so the unfused row read ~9 GB/s against a 1000 GB/s part — a
number that should itself have looked impossible.

**Fixed:** three traffic models (`fused`, `ideal_unfused`, `torch_unfused`),
per-implementation byte accounting, and a corrected ceiling of **97.0×** which
the measured 46–64× sits comfortably under.

**The lesson worth keeping:** a sanity check firing is *not* proof that the thing
being checked is broken. It means the check and the measurement disagree, and
either can be at fault. Here the guard did exactly its job — it caught a bad
model before that model reached `RESULTS.md`.

---

## D-022 — Four rentals to not achieve G6, and what each cost
**Phase:** P6
**Outcome:** vLLM never served. **$0.09** across three short attempts
(**$0.36 cumulative**, against a $7.00 cap). Every attempt found a real,
distinct bug; all are fixed:

| # | Blocker | Fix |
|---|---|---|
| 1 | `rsync` had nowhere to write — the PyTorch image ships `/workspace`, the vLLM image does not, and rsync will not create a multi-level destination. The error was then **swallowed by `\| tail -2`** and resurfaced two stages later as a confusing ssh failure. | `mkdir -p` first; no output suppression; verify the gate script landed *before* spending rental time |
| 2 | macOS ships openrsync ("rsync 2.6.9 compatible", 2006) which predates `--info` and replies with a usage dump | use only flags that existed in 2.6.9 |
| 3 | A single `Permission denied` was treated as fatal — but vast.ai's own banner says to retry, because account keys lag instance boot. It killed a run whose key was registered and had already worked twice. | retry 8 times before concluding the key is absent |
| 4 | `--disable-log-requests` was removed in vLLM 0.26 | drop the flag |

**The final blocker is host-side and not fixable in the container.** A host
advertising *"CUDA 13.2"* turned out to have driver **12020 (12.2)**, while
`vllm/vllm-openai` ships CUDA 13.0. The container's forward-compatibility
libraries then fail with `CUDA error 804: forward compatibility was attempted on
non supported HW`. The offer filter asked for `cuda_vers >= 12.1`, which is far
too permissive; it now requires `>= 12.8`.

**The process lesson, which is the transferable one:** attempt 4 only became
diagnosable because the wait loop was changed to print *the server's own last log
line* every 30 s instead of dots. The previous silent dot-loop expired after six
minutes having told me nothing at all. **When a wait loop times out, the thing
you most need is what it was waiting on.**

---

## D-023 — Three failed LoRA configurations, and what each one actually was
**Phase:** P4
**Why this is worth writing down:** all three failures printed a *plausible*
training log. None raised an error. Two of them wrote checkpoint files.

| Config | Symptom | Cause |
|---|---|---|
| `--mask-prompt`, 8 layers, batch 4 | `Train loss 0.000, Trained Tokens 0` for 140 iterations; peak mem **19.7 GB**; checkpoints written | Prompt masking consumed the whole sequence (these records carry a **system** turn), leaving zero unmasked tokens. No gradient signal; `mlx_lm` reports that as a clean zero. See D-018. |
| no mask, **8 layers, batch 4** | *Same* `Trained Tokens 0` and *same* **19.7 GB** peak — even with the flag removed | Not diagnosed. Removing `--mask-prompt` was necessary but **not sufficient**; the 8-layer/batch-4 shape reproduces the identical signature. Since the memory figure is also identical and 19.7 GB on a 16 GiB machine means swapping, the likeliest story is an allocation failure degrading to a no-op rather than raising. **Recorded as unexplained rather than guessed at.** |
| 4 layers, batch 2, **lr 2e-4** | Trains for real (4,066 tokens by iter 10) but loss **diverges**: 2.04 → 2.73 → 6.19 | Learning rate far too high for a 2-example batch. Tiny batches give noisy gradients; 2e-4 is an aggressive LoRA rate even at batch 32. |

**Shipped:** 4 layers, batch 2, **lr 3e-5**, 200 iterations, `max_seq_length 320`
(p99 of the corpus is 261 tokens, so nothing is truncated). Converges:
val 2.494 → train **0.476** by iteration 40, ~6.7 s/iter, 5.9 GB peak.

**The habit that caught all three:** read the training log for the first ~40
iterations rather than launching and walking away. `Trained Tokens 0` and a loss
that *rises* are both visible within two minutes, and both were invisible in the
exit code, which was 0 every time.

---

## D-024 — Nine rentals, $0.6 0, and G6 still not finished
**Phase:** P5/P6
**Outcome so far:** vLLM **loaded and served the LoRA adapter** — the server
reached healthy state in 275 s with `--enable-lora --lora-modules hindi=…
--max-lora-rank 8`. That is the hard half of G6. But **no request has ever
completed through it**, so there is no Mode-A latency number and G6 stays
PARTIAL.

**Every attempt found a real, distinct defect.** All are fixed and committed:

| # | Blocker | Why it was invisible beforehand |
|---|---|---|
| 1 | `vastai destroy` prompts `[y/N]`, aborts on EOF | The trap ran, printed "Aborted.", and the ledger recorded a clean shutdown while the instance kept billing |
| 2 | No SSH key on the account | `search offers` works unauthenticated, so nothing earlier had exercised auth |
| 3 | SSH probe tested output, not exit code | vast.ai prints a welcome banner on every success, so "empty output" never happened |
| 4 | `/workspace` absent on the vLLM image | Differs from the PyTorch image; and `\| tail -2` swallowed the rsync error |
| 5 | macOS ships rsync 2.6.9 (2006) | `--info` did not exist yet; it answers with a usage dump, not an error |
| 6 | One `Permission denied` treated as fatal | Account keys lag instance boot; vast.ai's own banner says to retry |
| 7 | `--disable-log-requests` removed in vLLM 0.26 | Only visible once the wait loop printed the server's log instead of dots |
| 8 | Host advertised CUDA 13.2, had a **12.2 driver** | `CUDA error 804`; the offer field is not the driver version |
| 9 | `rsync --exclude models` dropped the adapter | vLLM would have served the **base model** while the run looked successful |
| 10 | Advertised `inet_up` 809 Mbit/s, actual **~6 KB/s** | It is a self-reported benchmark, not throughput from where you are |
| 11 | Probe hardcoded `"model": "local"` | llama.cpp ignores the field; vLLM 404s on it |

**Two of my own guards were wrong in the same way.** The throughput probe first
hardcoded "abort under 200 KB/s" and rejected a host doing 157 KB/s — which
would have finished in 45 seconds. Then the payload estimate took `du` of the
whole repo and divided by five, reporting 1660 MB against a real 33 MB and
producing a 25 000-second estimate. Both were **invented numbers standing in for
measured ones**, which is exactly the failure the guards existed to prevent.
The rule that came out of it: a guard must compare a *measured* quantity against
a *stated budget* — never against a threshold picked by feel.

**The most reusable lesson** is #7. A wait loop that prints dots tells you
nothing when it expires; one that prints the last line of the thing it is
waiting for turns a dead rental into a one-line fix. Every wait loop in
`scripts/gpu/` now does the latter.

**Cost discipline held throughout:** every instance was destroyed, verified by
`destroy_all.sh` after each attempt, and the ledger carries the real per-attempt
cost. Total **$0.60 of $7.00**.

---

## D-025 — The VAD was silently deaf for the entire project, and what found it
**Phase:** P7 (revisited)
**Chose:** Feed each 512-sample frame to Silero v5 as `[64 context samples |
512 new samples]` with a 0-d `sr` scalar, matching the official wrapper; add a
regression test that runs the REAL model on REAL recorded Hindi speech.
**Why:** The G4 cessation harness was the first code in the project to feed
real speech through the Rust Silero wrapper — and 30/30 trials failed to fire.
The wrapper fed bare 512-sample frames; the model ran without error and
returned probabilities of **~0.001 on clear human speech**. With the context
prefix, the same audio scores 1.000.

Why nothing caught it earlier: the replay harness bypasses the VAD entirely
(WAVs are pre-endpointed), the endpointer is unit-tested against *synthetic*
probability streams, and no live-microphone session had ever been run. So the
entire live path — G1's "no text typed" loop and G4's barge-in — depended on a
component that had never once been exercised with real input. The module's own
doc comment even warned about this exact failure *shape* for the LSTM state
("the model still runs and still returns plausible probabilities") while the
same trap sat unnoticed in the input format.

The general rule this adds to the project's collection: **a component that has
never processed real input is not integrated, no matter how green the unit
tests are.** The new `real_speech_produces_confident_probabilities_and_fires_bargein`
test pins it: max prob must exceed 0.9 on a corpus file and BargeIn must
actually fire through the endpointer.

---

## D-026 — Speculative ASR: the encode hides inside the hangover the metric refuses to count
**Phase:** P5 (revisited)
**Chose:** Start the full-utterance encode at the endpointer's new
`SilenceCandidate` event (the first silent frame) on a dedicated worker
thread, and let `SpeechEnd` — fired one hangover (320 ms) later — collect the
result. Replay reproduces the live timeline exactly: submit at silence onset
plus one frame, endpoint at silence onset plus hangover, both actually slept.
**Why:** §7 starts `voice_to_voice_ms` at the VAD's end-of-speech *event*,
which by design trails the talker going quiet by the hangover window. That
window exists for turn-taking correctness, not for measurement flattery — but
work done inside it is work the user never waits for. The encode takes
~170–210 ms at RTF 0.058; the hangover is 320 ms; so the transcript is
(almost always) ready the instant the clock starts.

Alternatives considered: chunked incremental conformer encoding (true
streaming) was rejected because IndicConformer is full-context — chunked
attention degrades WER, and the win would have to be re-verified against a new
WER measurement. The speculative approach encodes exactly the same audio the
inline path encodes, so equivalence is checkable: **8/8 transcripts
byte-identical** in the paired validation, ASR-after-endpoint 190–368 ms →
1.5–57 ms.

Honesty mechanics: if speech resumes (`SilenceAbort`), the job is discarded
and a fresh submission supersedes it in the worker queue; if the speculative
job dies, the turn re-encodes inline and pays full price *in the recorded
numbers*. `mark_asr_final` stamps when the transcript was actually in hand,
so a slow speculative encode shows up rather than being assumed away. The
`stream-asr` ablation row, which previously measured nothing (the flag was
plumbed and unread — see §D of PROGRESS.md), now measures this mechanism.

## D-027 — The adapter that applied to nothing: verify the interface, not just the math

The MLX→PEFT converter emitted LoRA keys with mlx-lm's module paths —
`language_model.model.layers…` — while the HF transformers build of the same
text-only Qwen3.5-2B checkpoint has no `language_model` nesting. PEFT resolves
adapter keys against the model it is handed and **silently applies nothing on
a miss**, so base, +lora, and merged all produced identical text. Every PEFT
load of this adapter to date had been a no-op.

Two things let it survive that long:

1. **The converter's verification checked the transform, not the interface.**
   `verify()` proves A@B is numerically preserved through the layout change —
   a check that passes with every key wrong. What was missing was resolving
   the emitted stems against the real module tree; the converter now
   meta-inits the base model (config only, no weights) and asserts every stem
   exists (31/31). It would have failed loudly on day one.
2. **Nothing in the serving path validates key coverage either.** The failure
   surfaced only because the GPU merge script probes base-vs-merged output
   and warns on equality — a single greedy prompt, so it can also false-alarm
   (after the fix, the probe prompt still coincides; two discriminative
   prompts differ, which is what proved the fix live).

Also recorded: transformers versions disagree about this tree over time. The
same checkpoint materializes as `model.layers…` under both the local version
and the rental's 5.14.1 — but any future version drift re-opens the question,
which is exactly why the check runs against the tree at conversion time.

## D-028 — Pin the vllm↔transformers pairing; "latest of both" is not a configuration

`pip install vllm==0.26.0` on a plain PyTorch image resolves transformers to
the newest release. vllm 0.26.0 declares `transformers>=5.5.3`, and by 5.14.1
transformers had split Qwen3.5's config into `Qwen3_5TextConfig` — vllm's
isinstance check (against the class it imports from transformers when
available) fails with "Invalid type of HuggingFace config", after
torch.compile has already burned 40 s. The floor version, 5.5.3, returns the
pre-split `Qwen3_5Config` and satisfies **both** consumers — verified on the
rental by (a) a full `from_pretrained` + CUDA `generate()` (the R1 baseline
path) and (b) vLLM reaching healthy. The remote script now pins it.

The wider lesson mirrors D-024's: the vllm/vllm-openai docker image ships a
tested pairing but costs a ~10 GB pull that killed a rental; a small base
image plus pip costs a version-resolution lottery instead. Either way the
pairing must be pinned by evidence, not resolved by the day's PyPI state.

## D-029 — A destroy is confirmed by the API saying "gone", not by silence

During a local network outage the provision script's destroy path ran, its
API call failed, and the verification — `grep` over an EMPTY instance list —
printed "confirmed destroyed" while the box kept billing for another hour.
The false positive was found only because the next session re-checked
`vastai show instances` on recovery (append-only ledger correction follows in
BUDGET.md; the instance was then reused rather than wasted, since it held a
fully provisioned cache).

The verification now parses the API response and treats parse-failure or
empty output as **UNVERIFIED**, printing the manual commands loudly. Same
family as D-024's guard lessons: a guard that cannot tell "checked and clean"
from "could not check" will eventually report the one as the other, in
whichever direction is most expensive.

## D-030 — Three ways an adapter can serve nothing, and the A/B that outranks every log line

The full chain, in the order it was excavated on the twelfth rental:

1. **Key nesting** (D-027) — PEFT applied nothing because the converter kept
   mlx-lm's `language_model.` module prefix. Fixed with a module-tree
   assertion at conversion time.
2. **Scale convention** — mlx_lm multiplies the LoRA delta by
   `lora_parameters.scale` **directly** (`(scale * B) @ A` in
   `tuner/lora.py`), while PEFT applies `lora_alpha / r`. Mapping
   `scale=20 → lora_alpha=20` under-drove the adapter **8×**: outputs
   differed just enough to pass a differ-check and still lose every trained
   behaviour (the served cells read *worse* than base). `lora_alpha =
   scale × r = 160` restored the trained deltas exactly: served emoji
   43.3 → 0.0 %, markdown 3.3 → 0.0 %, words 24.6 → 15.8, degenerate 0.0 %.
3. **Runtime-LoRA inertness** — with keys and scale both correct, vLLM
   0.26's `--lora-modules` path still applied **zero delta** to this hybrid
   linear-attention architecture: temperature-0 requests under the adapter
   name and the base name returned byte-identical text, with no warning in
   any log. The serve that counts uses the **merged** weights (rebuilt as a
   composite checkpoint: LoRA-merged text tensors unioned with the base
   vision tower, plus the hub-format config, because the text-only save is
   rejected by vllm's config check).

A fourth, adjacent: PEFT application is itself version-dependent — under
transformers 5.5.3 the same checkpoint loads through an aliased module view
(weights stored `model.language_model.*`) and adapter injection is cosmetic;
under 5.14.1 it is real. The merge therefore runs under 5.14.1 and the serve
under 5.5.3, each pinned for its own reason.

The rule this file keeps re-learning, now in its sharpest form: **"loaded
without error" is not evidence. Route a discriminative prompt through the
exact serving path and diff the outputs; only the delta is evidence.**
