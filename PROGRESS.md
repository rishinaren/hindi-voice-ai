# PROGRESS

Continuously updated so an interrupted session can resume. Newest entry at the
bottom of each phase.

**Current phase:** P1 — component bake-off
**Budget spent:** $0.00 / $7.00
**Open blocks:** BLOCK-1 (no cloud-GPU credential) — partial, GPU gates only

---

## P0 — Repo skeleton, env, hardware inventory ✅ COMPLETE

Exit gate: `make check` passes; environment documented. **Passed 2026-08-02.**

Done:
- Repo skeleton + `git init`.
- Hardware inventory → [`docs/HARDWARE.md`](docs/HARDWARE.md). Apple M3, 8 cores,
  16 GiB RAM, **no NVIDIA GPU**, **12.4 GB free disk at start** (8.6 GB after
  toolchain install).
- Rust 1.97.1 via Homebrew rustup. Non-obvious: shims live in
  `/opt/homebrew/opt/rustup/bin`, not `~/.cargo/bin` (DECISIONS.md D-005).
- Python 3.11.15 venv with torch 2.13, transformers 5.14.1, peft 0.20, mlx-lm
  0.31.3, onnxruntime 1.28, librosa, datasets. 83 pinned deps in
  `requirements.txt`.
- MLX Metal backend verified live — this is what makes free local LoRA training
  possible (D-004).
- `make check` / `make space` / `make clean-models` implemented.
- `BLOCKED.md` opened with BLOCK-1: no `VAST_API_KEY` / `RUNPOD_API_KEY`.

Findings that changed the plan:
1. **No GPU + no cloud credential.** Gates G3, G6, G8 cannot be *measured*.
   Everything else proceeds locally. The GPU code still gets written and
   committed so it runs on first contact with an instance.
2. **Disk is the binding local constraint**, not compute. 8.6 GB free forces
   sequential delete-after-measure benchmarking (D-006) and a 4-bit training
   base (D-004).
3. **Repo path contains a space** (`voice proj`). Every shell script must quote
   paths; already caused one bug in `check_env.sh`.
4. Built-in `MacBook Air Microphone` / `MacBook Air Speakers` exist alongside the
   Bluetooth AirPods — demos use the built-ins so the audible artifact isn't
   distorted by BT transport latency.

---

## P1 — Component bake-off ⏳ IN PROGRESS

Exit gate: bake-off tables committed; stack chosen with written justification.

