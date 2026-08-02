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
