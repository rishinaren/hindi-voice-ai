# hindi-voice-ai

`Rust` `vLLM` `CUDA` `Triton` `LoRA` `llama.cpp` `ONNX`

Spoken Hindi in → LoRA-tuned Qwen3.5-2B → spoken Hindi out. Interruptible. Runs offline on a laptop CPU, or served by vLLM on a GPU.

## architecture

```
mic ──▶ [Rust orchestrator]
          ├─ VAD + endpointing        Silero VAD via ONNX Runtime, in-process
          ├─ speculative ASR          IndicConformer CTC, encode runs inside the
          │                           320 ms VAD hangover → 2 ms on the clock
          ├─ LLM                      llama.cpp (CPU) or vLLM (GPU), SSE streaming
          ├─ clause splitter          TTS starts on clause 1, not the full reply
          └─ TTS ──▶ speaker          Kokoro-82M, local service
        barge-in: VAD fires during playback → LLM request cancelled server-side
                  (0/400 tokens decoded after onset, 30/30) → audio flushed
```

## numbers

### voice-to-voice latency — GPU (RTX 4090, vLLM, 50 real-speech turns/row)

| config (cumulative) | p50 | p95 |
|---|---:|---:|
| HF `generate()` bf16, whole-reply TTS | 5743 ms | 10303 |
| + vLLM | 3673 ms | 7540 |
| + speculative ASR | 4198 ms | 7153 |
| + clause-streamed TTS | 1643 ms | 1825 |
| **+ LoRA-merged weights** | **1588 ms** | **1760** |

**3.5×** end-to-end (**3.62×** on LoRA weights). Final stage medians: ASR **1.3 ms** · LLM **51.5 ms** · TTS **1531.8 ms**.

### voice-to-voice latency — CPU (M3, fanless; measured in two opposite row orders to bound thermal bias)

| config | fwd p50 | rev p50 |
|---|---:|---:|
| naive Python baseline (HF fp32, whole-reply TTS) | 16139 ms | — |
| llama.cpp Q4_K_M + prompt-prefix cache | 11883 ms | 11632 |
| + speculative ASR | 14608 ms | 12140 |
| + clause-streamed TTS | **9035 ms** | **9566** |

Same-binary structure-isolated ablation (119 turns): **2.92×** (21165 → 7243 ms). Prompt cache alone: **4.34×** TTFT.

### CUDA / Triton kernel — fused 4-bit dequant+GEMV (RTX 4090)

| | |
|---|---|
| vs unfused PyTorch | **63.6×** (11008×4096), 46.0× (4096²) |
| bandwidth | **540.8 GB/s = 54 % of peak** |
| vs own Triton kernel | **8.5×** |
| numerics | 22/22 tests on hardware |

### LoRA (trained locally on the M3 via MLX, $0.00, 1.4 M params)

| metric | base | LoRA (MLX eval) | LoRA (served by vLLM) |
|---|---:|---:|---:|
| emoji | 56.7 % | 0 % | **0 %** (base cell: 43.3 %) |
| markdown | 33.3 % | 0 % | **0 %** |
| reply length | 29 w | 10 w | 15.8 w |

### barge-in

| | |
|---|---|
| tokens decoded after interrupt | **0** / 400 possible, 30/30 trials |
| onset → silence | **98 ms p50** (972 ms p95 strict; detection→silence 10.5 ms p95) |

### ASR / TTS / offline

| | |
|---|---|
| ASR | IndicConformer, **12.46 % WER** on real FLEURS Hindi, 17× realtime, CPU |
| TTS | Kokoro-82M `uint8f16`, RTF **0.341** CPU |
| offline stack | **1.92 GB** disk, **0** non-loopback connections over a 10-turn conversation |
| GPU spend | **$1.98** itemized / $7.00 cap, ledger in [`BUDGET.md`](BUDGET.md) |

## plots

![ablation](demo/ablation.png)
![latency histogram](demo/latency_histogram.png)

## audio

`demo/modea/conversation_gpu_lora.wav` — 50 turns, real speech → vLLM (LoRA) → clause-streamed TTS
`demo/smoke.wav` · `demo/conversation_cpu_optimised.wav` · `demo/conversation_offline_cpu.wav`

## run

```bash
make setup      # toolchain + pinned deps (macOS, Apple silicon)
make models     # ~2.3 GB models + Hindi eval set; no HF_TOKEN, nothing gated
make demo       # spoken Hindi conversation, CPU, fully local
make bench      # regenerate every table
make test       # cargo test + pytest
```

## docs

[`RESULTS.md`](RESULTS.md) — every number, gate-by-gate verdicts, raw file for each cell
[`DECISIONS.md`](DECISIONS.md) — 30 decision records, including the failures
[`docs/KERNEL.md`](docs/KERNEL.md) — kernel design
[`BUDGET.md`](BUDGET.md) — append-only rental ledger
[`LICENSES.md`](LICENSES.md) — all permissive, verified per-repo

MIT.
