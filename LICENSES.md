# LICENSES

Every model weight, dataset, and corpus this build downloads, with its license.
Required by §3. Preference order: MIT / Apache-2.0 / CC0 / CC-BY.

**Licenses are verified from the repo's own `LICENSE` file or model card, not
from the Hugging Face license tag.** That distinction caught a real problem —
see the sarvam-1 row under exclusions.

## Models in the shipped stack

| Artifact | Source | License | Used for | Size |
|---|---|---|---|---:|
| Silero VAD v5 (ONNX) | `istupakov/silero-vad-onnx` | MIT | voice activity detection, endpointing, barge-in | 2.3 MB |
| IndicConformer Hindi (ONNX, fp32) | `OpenVoiceOS/ai4bharat-indicconformer-hi-onnx` | MIT | streaming Hindi ASR (CTC) | 482 MB |
| IndicConformer Hindi (ONNX, int8) | same repo | MIT | quantization-delta measurement | 138 MB |
| Kokoro-82M (ONNX, `uint8f16`) | `onnx-community/Kokoro-82M-v1.0-ONNX` | Apache-2.0 | Hindi TTS | 114 MB |
| Kokoro voice packs (`hf_alpha`, `hf_beta`, `hm_omega`, `hm_psi`) | `hexgrad/Kokoro-82M` | Apache-2.0 | Hindi voices | 0.5 MB each |
| Qwen3.5-2B (MLX, 4-bit) | `mlx-community/Qwen3.5-2B-MLX-4bit` | Apache-2.0 | conversational LLM + LoRA base | 1.7 GB |

## Models evaluated and not shipped

All downloaded, measured, and recorded in `bench/raw/`. Tokenizers only unless
noted.

| Artifact | License | Outcome |
|---|---|---|
| `Qwen/Qwen3.5-4B` (MLX 4-bit) | Apache-2.0 | measured, too slow on this hardware; weights deleted |
| `Qwen/Qwen3-4B-Instruct-2507` | Apache-2.0 | tokenizer only |
| `HuggingFaceTB/SmolLM3-3B` | Apache-2.0 | tokenizer only; Hindi not a supported language |
| `ibm-granite/granite-4.0-micro` | Apache-2.0 | tokenizer only; worst Hindi fertility measured |
| `bharatgenai/Param-1-2.9B-Instruct` | Apache-2.0 | tokenizer only; custom architecture, unservable |
| `bharatgenai/Param-1` | Apache-2.0 | tokenizer only |
| `soketlabs/pragna-1b` | Apache-2.0 | tokenizer only; live fallback candidate |

## Datasets

| Dataset | Source | License | Used for |
|---|---|---|---|
| FLEURS `hi_in` dev (239 utterances, 158 MB) | `google/fleurs` | CC-BY-4.0 | Hindi ASR WER evaluation; Hindi corpus for tokenizer fertility |

Only the **dev** split is fetched. `train` (1.3 GB) is neither needed nor
downloaded.

## Software dependencies

Recorded via lockfiles rather than restated:
- Python: `requirements.txt` (83 pinned packages)
- Rust: `rust/orchestrator/Cargo.lock`

Notable runtime components: ONNX Runtime (MIT), espeak-ng (GPL-3.0 — invoked as
a **separate binary** for grapheme-to-phoneme only, not linked into any
distributed artifact), misaki (Apache-2.0), MLX (MIT).

## Deliberate exclusions

| Artifact | License / status | Why excluded |
|---|---|---|
| `sarvamai/sarvam-1` | **Sarvam non-commercial** (per `LICENSE.md`; the HF license tag is **blank**) | Best Hindi tokenizer fertility measured anywhere in this build (1.260 tok/word). Excluded anyway: §3 asks for permissive licenses, and shipping non-commercial weights in a portfolio artifact is a liability a 1.05× fertility edge does not buy off. **The blank Hub tag would have let this through if the license had been taken from metadata instead of the repo.** |
| `sarvamai/sarvam-1-v0.5` | `other` | same family, unresolved terms |
| `google/gemma-3-4b-it` | gated | requires `HF_TOKEN`, which is unset; excluding gated repos keeps the build reproducible from a clean clone with no credentials |
| `ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large` | MIT but **gated** | needs `HF_TOKEN`. The non-gated MIT ONNX mirror is used instead. |
| `ai4bharat/indic-conformer-600m-multilingual` | MIT but **gated** | same |
| `ai4bharat/indic-parler-tts` | Apache-2.0 but **gated** | needs `HF_TOKEN`; also 3.7 GB and 880 M params, not realtime on CPU |
| `sarvamai/sarvam-translate` | GPL-3.0 | copyleft; not used |
