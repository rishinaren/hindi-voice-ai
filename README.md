# Conversational Hindi Voice AI

A spoken **Hindi** voice assistant you talk to through a microphone and hear
reply through speakers, plus the measurement harness that proves what it does.

~600 million people speak Hindi, and essentially every good conversational voice
assistant is English-first. The interesting problem is Hindi voice AI that runs
**locally, offline, on hardware people actually own** — so this optimises for
latency and offline-capability rather than raw model quality.

Two modes:

| Mode | Path | Status |
|---|---|---|
| **B — offline / laptop** | llama.cpp Q4_K_M + quantized ASR/TTS, CPU only, no network | **working, measured** |
| **A — GPU / server** | vLLM serving the LoRA-merged model + speculative ASR + clause-streamed TTS (RTX 4090) | **working, measured** — 1588 ms p50 voice-to-voice, **3.5×** over the same-GPU §7 baseline; 4-bit row honestly unmeasured (no AWQ artifact). See [`RESULTS.md`](RESULTS.md) §C |

Read [`RESULTS.md`](RESULTS.md) for every measured number and a gate-by-gate
verdict, [`DECISIONS.md`](DECISIONS.md) for why each component was chosen, and
[`BLOCKED.md`](BLOCKED.md) for what is not measured and exactly why.

---

## 60-second quickstart

From a clean clone on macOS (Apple silicon):

```bash
make setup
```

That installs the Rust toolchain, a Python 3.11 venv, `ffmpeg`, `cmake`, and
every pinned dependency, then verifies the environment.

```bash
make check
```

Expect `make check: PASSED` (one warning about the missing cloud-GPU credential
is normal and only affects Mode A).

Fetch the models (~2.3 GB) and the Hindi speech eval set (~158 MB):

```bash
make models
```

Start the two services, then talk to it:

```bash
make demo
```

`make demo` starts the CPU llama.cpp server and the Kokoro TTS service, waits
for both to be healthy, and runs a spoken Hindi conversation.

---

## What's in the box

```
rust/orchestrator/     the realtime path: capture, VAD, endpointing, barge-in,
                       ASR, streaming glue, playback, and the §7 metrics
python/asr/            log-Mel frontend + IndicConformer CTC (reference impl)
python/bake_off/       the component bake-off that chose the stack
python/lora/           Hindi SFT dataset builder, training, held-out eval
python/tts_service.py  Kokoro Hindi TTS as a local service
kernels/               fused 4-bit dequant+GEMV in CUDA C++ and OpenAI Triton
bench/raw/             every raw measurement, committed
docs/BAKEOFF.md        the component bake-off tables
```

## The stack, and why

Chosen by measurement — full reasoning in [`DECISIONS.md`](DECISIONS.md) and
[`docs/BAKEOFF.md`](docs/BAKEOFF.md).

| Stage | Choice | Licence | Size | Measured |
|---|---|---|---:|---|
| VAD | Silero VAD v5 (ONNX) | MIT | 2.3 MB | 32 ms frames |
| ASR | IndicConformer Hindi (ONNX, fp32) | MIT | 482 MB | **WER 12.46 %**, RTF 0.058 |
| LLM | Qwen3.5-2B, 4-bit | Apache-2.0 | 1.28 GB | 12.8 tok/s CPU decode |
| TTS | Kokoro-82M (ONNX `uint8f16`) | Apache-2.0 | 114 MB | **RTF 0.341** |

Everything is permissively licensed and **non-gated**, so the whole build runs
from a clean clone with **no `HF_TOKEN` and no credentials of any kind**.

## Reproducing the numbers

```bash
make bench          # full measurement harness, regenerates every table
make offline-test   # G9: full conversation with the network down, with egress proof
make test           # cargo test + pytest
```

Every number in `RESULTS.md` names the script that regenerates it and the raw
file it came from.

## Architecture

```
mic ──▶ [Rust orchestrator]
          ├─ VAD + endpointing        Silero VAD via ONNX Runtime, in-process
          ├─ streaming ASR            IndicConformer CTC, in-process
          ├─ LLM                      llama.cpp (CPU) or vLLM (GPU), SSE streaming
          ├─ clause splitter          TTS starts on the first clause, not the reply
          └─ TTS ──▶ speaker          Kokoro, local service
        barge-in: VAD fires during playback → cancel the LLM request
                  (connection closed, generation actually aborted), flush audio
```

Two design notes that matter more than they look:

**The first clause is cut deliberately short.** Kokoro synthesises a whole clause
in one pass, so time-to-first-audio is the full synthesis time of clause 1. At
the measured RTF of 0.341 a 4-second first clause costs ~1360 ms before any
sound; an 0.8-second one costs ~270 ms. Later clauses are synthesised while the
previous one plays, so they get longer, prosody-friendly limits.

**ASR runs in-process; TTS is a service.** ASR sits between the VAD endpoint and
the LLM request, so every millisecond lands in the headline metric — an IPC hop
would be pure added latency. TTS's blocker is grapheme-to-phoneme (espeak-ng via
`misaki`), which would have to be reimplemented *exactly* in Rust or the audio
changes; it sits downstream of first-audio for every clause after the first, so
the loopback hop costs nothing that matters. Full reasoning: D-017.

## Requirements

- macOS on Apple silicon (developed on an M3, 8 cores, 16 GiB)
- ~4 GB free disk for models and build artifacts
- Homebrew
- **No GPU required.** No API keys required.

Mode A additionally needs an NVIDIA GPU; set `VAST_API_KEY` or `RUNPOD_API_KEY`
to unblock it (see [`BLOCKED.md`](BLOCKED.md)).

## Licence

Code MIT. Model and dataset licences are recorded individually in
[`LICENSES.md`](LICENSES.md) — all permissive, all verified from each repo's own
licence file rather than from Hub metadata (which caught one non-commercial
model carrying a blank licence tag).
