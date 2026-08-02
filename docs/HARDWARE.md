# Hardware & environment inventory

Captured **2026-08-02** at the start of the build. Every benchmark in this repo
states which of these machines it ran on.

## Machine L1 — the local laptop (the only hardware available at build start)

| Property | Value | How measured |
|---|---|---|
| Model | Apple MacBook Air, `Mac16,12` class (M3) | `uname -a`, `sysctl` |
| SoC | Apple M3 | `sysctl -n machdep.cpu.brand_string` |
| CPU cores | 8 total / 8 physical / 8 logical | `sysctl -n hw.ncpu hw.physicalcpu hw.logicalcpu` |
| RAM | 16 GiB (17,179,869,184 B) | `sysctl -n hw.memsize` |
| GPU | Apple integrated (Metal). **No NVIDIA, no CUDA.** | platform |
| OS | macOS 26.5.2 (build 25F84), Darwin 25.5.0, arm64 | `sw_vers`, `uname -a` |
| Free disk at start | **12.4 GB** (228 GiB volume, 95% full) | `df -h`, `diskutil info` |
| Python | 3.11.15 (Homebrew) in `./.venv` | `python -VV` |
| Rust | rustc 1.97.1 / cargo 1.97.1 (aarch64-apple-darwin) | `rustc --version` |
| ffmpeg | present at `/opt/homebrew/bin/ffmpeg` | `which ffmpeg` |

### Audio devices present

| Device | Role | Note |
|---|---|---|
| AirPods Pro | default input **and** output | **Bluetooth** — adds transport latency downstream of our measurement point |
| Background Music | virtual in/out, 44.1 kHz | usable as a loopback / virtual-mic for repeatable replay |

**Latency measurement note:** §7 of the brief defines the stop timestamp as *"the
first audio sample of the reply is handed to the output device."* That boundary
sits **before** the Bluetooth transport, so the AirPods' radio latency (typically
120–180 ms) is correctly excluded from `voice_to_voice_ms`. It is real latency a
human would perceive, so it is reported as a separate, clearly-labelled column
rather than folded into or omitted from the headline number. Demo recordings use
the built-in mic/speakers where possible to keep the audible artifact honest.

## Machine G1 — rented GPU (NOT YET AVAILABLE)

Mode A (vLLM, CUDA kernel, 4-bit AWQ/GPTQ) requires an NVIDIA GPU. This machine
does not have one and none has been rented, because no cloud credential is
present in the environment. See [`BLOCKED.md`](../BLOCKED.md).

Every GPU-path benchmark table in this repo is therefore either **empty and
marked BLOCKED**, or **measured on L1's CPU and labelled as such**. No GPU number
in this repo is estimated, extrapolated, or copied from a vendor datasheet.

## Constraints this inventory imposes on the plan

1. **No CUDA locally.** vLLM (G6) and the CUDA kernel benchmark (G8) cannot be
   *measured* here at all. Both are written and committed; both are gated on a
   rented instance.
2. **12.4 GB free disk.** A 4 B model in bf16 is ~8 GB — that alone would fill
   the disk. Consequences, all of which shaped real decisions in `DECISIONS.md`:
   - The LLM bake-off runs **sequentially with delete-after-measure**, never
     holding two candidate models on disk at once.
   - LoRA training uses a **4-bit quantized base** (QLoRA-style, via MLX) rather
     than bf16 weights.
   - `make clean-models` exists and is used aggressively between phases.
3. **8 CPU cores, 16 GB RAM, unified memory.** This is genuinely representative
   of "a laptop people actually own", which is the point of Mode B. CPU numbers
   measured here are the honest headline for the offline claim.
