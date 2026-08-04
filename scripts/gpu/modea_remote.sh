#!/usr/bin/env bash
# Mode A on the rented GPU box: vLLM + LoRA + 4-bit, measured end to end.
#
# Runs ON the instance (pytorch base image), driven by modea_campaign.sh.
# Produces, under bench/results/modea/:
#   latency_r1_baseline.jsonl   §7 baseline: HF generate(), non-streaming, GPU
#   latency_r2_vllm.jsonl       + vLLM serving (bf16)
#   latency_r3_4bit.jsonl       + 4-bit quantisation
#   latency_r4_streamasr.jsonl  + speculative ASR
#   latency_r5_clausetts.jsonl  + clause-level TTS streaming
#   behaviour_*.json            G7 quality cells (base/LoRA × precision)
#   g6_trace.json               the served-LoRA request/response evidence
#   manifest.json               hardware, versions, step timings, fallbacks
#   vram.csv                    nvidia-smi samples across the measured rows
#
# Design rules carried over from nine prior rentals (D-024):
#   * every wait prints the last line of the thing it waits on when it expires
#   * every step is timed and recorded; a fallback that fires is recorded
#   * measured probes decide aborts, never invented thresholds

set -uo pipefail
cd /workspace/voice
R=bench/results/modea
mkdir -p "$R" logs demo
MANIFEST="$R/manifest.json"

TURNS="${TURNS:-50}"
CORPUS="${CORPUS:-data/replay/real_short}"
BASE_REPO="${BASE_REPO:-Qwen/Qwen3.5-2B}"
AWQ_REPO="${AWQ_REPO:-Qwen/Qwen3.5-2B-AWQ}"
ADAPTER=/workspace/voice/models/adapters/hindi-voice-lora-peft
PY=python3

note() { printf '\n── %s ──────────────────────────────────────────\n' "$*"; }
now_s() { date +%s; }

declare -A STEP_S
step_start() { STEP_T0=$(now_s); }
step_end() { STEP_S["$1"]=$(( $(now_s) - STEP_T0 )); echo "  [$1: ${STEP_S[$1]}s]"; }

FALLBACKS=()

note "environment"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
grep -m1 "model name" /proc/cpuinfo; nproc; free -g | head -2

# ---- measured download throughput; abort early on a hopeless host ---------
note "download throughput probe"
step_start
DL_BYTES=25000000
T0=$(now_s)
curl -so /dev/null --max-time 60 "https://speed.cloudflare.com/__down?bytes=$DL_BYTES" || true
EL=$(( $(now_s) - T0 )); [[ $EL -lt 1 ]] && EL=1
DL_MBPS=$(( DL_BYTES / EL / 1000000 ))
echo "  measured: ~${DL_MBPS} MB/s (25 MB in ${EL}s)"
# The payload ahead is ~6 GB (pip wheels + base model + AWQ + ONNX models).
# Below 4 MB/s that is >25 min of pure downloading — the rental dies pulling.
if (( DL_MBPS < 4 )); then
  echo "ABORT: ${DL_MBPS} MB/s cannot move ~6 GB inside the watchdog." >&2
  exit 3
fi
step_end download_probe

# ---- system deps + pip (vLLM pulls its own torch) --------------------------
note "apt + pip"
step_start
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1
# build-essential/pkg-config/libssl-dev/libasound2-dev: the pytorch *runtime*
# image has no C toolchain ("linker cc not found" killed attempt 3), reqwest's
# native-tls needs OpenSSL headers, and cpal on Linux needs ALSA headers even
# though the replay path never opens a device.
apt-get install -y -qq espeak-ng rsync build-essential pkg-config libssl-dev \
  libasound2-dev >/dev/null 2>&1 || \
  { echo "apt install failed"; exit 1; }
$PY -m pip install -q --upgrade pip 2>&1 | tail -1
# One resolved set, pinned where it matters. vllm==0.26.0 is the version that
# already demonstrated loading this adapter on rental 9.
# misaki's [hi] extra does not exist in 0.9.4 (pip warned on every attempt;
# attempt 11 finally paid for it when tts_service.py hit "No module named
# 'phonemizer'"). The local venv satisfies the import via phonemizer-fork, so
# install exactly what works locally, pinned.
# transformers is PINNED: vllm 0.26.0 declares >=5.5.3 but transformers
# later split Qwen3.5's config into Qwen3_5TextConfig, and vllm's
# isinstance check (against the class it imports FROM transformers) dies
# with "Invalid type of HuggingFace config". 5.5.3 returns the pre-split
# Qwen3_5Config that both vllm and HF generate() accept — verified by
# loading + generating on the rental before this pin was written down.
$PY -m pip install -q "vllm==0.26.0" "transformers==5.5.3" peft accelerate \
    "huggingface_hub[hf_transfer]" \
    onnxruntime-gpu soundfile "misaki==0.9.4" "phonemizer-fork==3.3.2" \
    "espeakng-loader==0.2.4" num2words 2>&1 | tail -2 || \
  { echo "pip install failed"; exit 1; }
step_end pip
# huggingface_hub 1.x REMOVED `huggingface-cli` (it prints a deprecation
# banner and exits nonzero — attempt 10 died on it after the build finally
# succeeded). The binary is `hf` now, same download flags. Likewise
# HF_HUB_ENABLE_HF_TRANSFER is dead; Xet high-performance replaces it.
export HF_XET_HIGH_PERFORMANCE=1
# The pytorch RUNTIME image has no nvcc, and FlashInfer JIT-compiles its
# sampling kernel at first use ("Could not find nvcc and default
# cuda_home='/usr/local/cuda' doesn't exist", raised from the engine's dummy
# sampler run). vLLM's native sampler ships prebuilt in the wheel.
export VLLM_USE_FLASHINFER_SAMPLER=0

# ---- long downloads start NOW, in the background, while rust builds --------
note "background downloads (base model, AWQ, ONNX models)"
step_start
( hf download "$BASE_REPO" --local-dir /workspace/qwen-base \
    >logs/dl_base.log 2>&1; echo $? >/tmp/rc_base ) &
( hf download "$AWQ_REPO" --local-dir /workspace/qwen-awq \
    >logs/dl_awq.log 2>&1; echo $? >/tmp/rc_awq ) &
( $PY scripts/fetch_models.py --skip-eval >logs/dl_onnx.log 2>&1; echo $? >/tmp/rc_onnx ) &

# ---- rust toolchain + orchestrator build (parallel with downloads) ---------
note "rust build"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal >/dev/null 2>&1
  source "$HOME/.cargo/env"
fi
# ort/load-dynamic: the crate's prebuilt STATIC onnxruntime archive wants a
# newer libstdc++ (GCC-12-era `_M_replace_cold`) than this Ubuntu 22.04 image
# has, and the link died on undefined symbols (attempt 7). Dynamic loading
# sidesteps the static link entirely; at runtime the binary dlopens the
# libonnxruntime.so that pip's onnxruntime-gpu already installed.
( cd rust/orchestrator && cargo build --release --features ort/load-dynamic ) \
  >logs/cargo.log 2>&1 || {
  echo "cargo build FAILED — last 20 lines:"; tail -20 logs/cargo.log; exit 1; }
BIN=rust/orchestrator/target/release/hindi-voice-orchestrator
ORT_DYLIB_PATH="$($PY - <<'EOF'
import glob, os, onnxruntime
d = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
cands = sorted(glob.glob(os.path.join(d, "libonnxruntime.so*")))
# Prefer the fully-versioned .so; the bare symlink may be absent in wheels.
print(cands[-1] if cands else "")
EOF
)"
[[ -n "$ORT_DYLIB_PATH" && -f "$ORT_DYLIB_PATH" ]] || {
  echo "could not locate libonnxruntime.so from the pip install"; exit 1; }
export ORT_DYLIB_PATH
echo "  built $BIN  (ORT_DYLIB_PATH=$ORT_DYLIB_PATH)"

wait
step_end downloads_and_build
RC_BASE=$(cat /tmp/rc_base 2>/dev/null || echo 1)
RC_AWQ=$(cat /tmp/rc_awq 2>/dev/null || echo 1)
RC_ONNX=$(cat /tmp/rc_onnx 2>/dev/null || echo 1)
[[ "$RC_BASE" == "0" ]] || { echo "base model download failed:"; tail -5 logs/dl_base.log; exit 1; }
[[ "$RC_ONNX" == "0" ]] || { echo "ONNX model fetch failed:"; tail -5 logs/dl_onnx.log; exit 1; }
if [[ "$RC_AWQ" != "0" ]]; then
  echo "  AWQ repo unavailable ($AWQ_REPO) — 4-bit row will try bitsandbytes"
  FALLBACKS+=("awq_repo_missing")
fi

# ---- merge (the §6-sanctioned fallback, and the baseline's weights) --------
note "LoRA merge"
step_start
MERGED=/workspace/merged
if $PY scripts/gpu/merge_lora.py --base /workspace/qwen-base \
     --adapter "$ADAPTER" --out "$MERGED" 2>&1 | tail -6; then
  MERGE_OK=1
else
  MERGE_OK=0; FALLBACKS+=("merge_failed")
  echo "  merge FAILED — baseline will use the base model (recorded)"
fi
step_end merge

# ---- TTS sidecar on CUDA ---------------------------------------------------
note "TTS service (Kokoro, CUDA, fp32 variant)"
step_start
nohup $PY -u python/tts_service.py --port 8090 --variant model --providers cuda \
  >logs/tts.log 2>&1 &
for i in $(seq 1 60); do
  curl -sm2 http://127.0.0.1:8090/health 2>/dev/null | grep -q ok && break
  sleep 2
  [[ $i == 60 ]] && { echo "TTS never came up — last log:"; tail -5 logs/tts.log; exit 1; }
done
curl -s http://127.0.0.1:8090/health; echo
step_end tts_up

# ---- vLLM helpers ----------------------------------------------------------
VLLM_PID=""
start_vllm() {  # start_vllm <logname> <args...>
  local log="logs/$1.log"; shift
  [[ -n "$VLLM_PID" ]] && { kill "$VLLM_PID" 2>/dev/null; wait "$VLLM_PID" 2>/dev/null; sleep 3; }
  # 0.55, not the usual 0.9: the 2B model is small (bf16 ≈ 4.5 GB + KV), and
  # the §7 baseline (HF generate, ~6 GB peak) must fit on the SAME GPU while
  # this server idles — same-hardware comparison, no server restart between.
  nohup vllm serve "$@" --port 8000 --gpu-memory-utilization 0.55 \
    --max-model-len 4096 >"$log" 2>&1 &
  VLLM_PID=$!
  local t0; t0=$(now_s)
  for i in $(seq 1 150); do
    if curl -sm2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "  vLLM healthy after $(( $(now_s) - t0 ))s  ($log)"
      return 0
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "  vLLM PROCESS DIED — last 25 lines of $log:"; tail -25 "$log"; return 1
    fi
    (( i % 15 == 0 )) && { echo "  waiting (${i}0s) — last line:"; tail -1 "$log"; }
    sleep 10
  done
  echo "  vLLM never became healthy — last 25 lines of $log:"; tail -25 "$log"
  return 1
}

smoke() {  # smoke <model-name> -> writes /tmp/smoke.json, returns 0 on real content
  curl -sm 60 http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"नमस्ते, कैसे हो?\"}],\"max_tokens\":24,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
    >/tmp/smoke.json 2>/dev/null
  $PY - <<'EOF'
import json,sys
try:
    d=json.load(open("/tmp/smoke.json"))
    c=(d["choices"][0]["message"].get("content") or "").strip()
    print("  smoke reply:", c[:60])
    sys.exit(0 if c else 1)
except Exception as e:
    print("  smoke FAILED:", open("/tmp/smoke.json").read()[:200])
    sys.exit(1)
EOF
}

# ---- serve attempt 1: base + adapter (the strong G6 claim) -----------------
note "vLLM: base + LoRA adapter"
step_start
LORA_SERVED=0
if start_vllm vllm_lora /workspace/qwen-base --served-model-name base \
     --enable-lora --lora-modules "hindi=$ADAPTER" --max-lora-rank 8; then
  if smoke hindi; then
    LORA_SERVED=1
    echo "  ✅ vLLM is serving the LoRA module 'hindi'"
    # G6 evidence: the exact request/response + the server's model list.
    { echo '{"request_model":"hindi","smoke":'; cat /tmp/smoke.json;
      echo ',"models":'; curl -sm5 http://127.0.0.1:8000/v1/models; echo '}'; } \
      > "$R/g6_trace.json"
  else
    FALLBACKS+=("lora_request_failed")
    tail -15 logs/vllm_lora.log
  fi
else
  FALLBACKS+=("lora_server_failed")
fi
step_end vllm_lora_attempt

MODEL_NAME=hindi
if [[ "$LORA_SERVED" == "0" ]]; then
  note "vLLM fallback: merged weights"
  [[ "$MERGE_OK" == "1" ]] || { echo "no merged model either — cannot continue"; exit 1; }
  start_vllm vllm_merged "$MERGED" --served-model-name merged || exit 1
  smoke merged || exit 1
  MODEL_NAME=merged
fi

# ---- VRAM sampler across all measured rows --------------------------------
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu \
  --format=csv,noheader -l 5 > "$R/vram.csv" 2>/dev/null &
VRAM_PID=$!

# ---- R1: the §7 baseline on this same GPU ---------------------------------
note "R1 baseline (HF generate, non-streaming, same GPU)"
step_start
BASELINE_MODEL="$MERGED"; [[ "$MERGE_OK" == "1" ]] || BASELINE_MODEL=/workspace/qwen-base
$PY python/bench/baseline_pipeline.py --model "$BASELINE_MODEL" \
  --device cuda --dtype bfloat16 --turns "$TURNS" --audio-dir "$CORPUS" \
  --out "$R/latency_r1_baseline.jsonl" 2>&1 | tail -6
step_end r1
[[ -s "$R/latency_r1_baseline.jsonl" ]] || { echo "R1 produced nothing"; exit 1; }

run_row() {  # run_row <key> <ablation> [extra args...]
  local key="$1" abl="$2"; shift 2
  note "row $key ($abl, model=$MODEL_NAME)"
  step_start
  RUST_LOG=error "$BIN" replay --audio-dir "$CORPUS" --turns "$TURNS" \
    --ablation "$abl" --llm-url http://127.0.0.1:8000/v1/chat/completions \
    --llm-model "$MODEL_NAME" --vllm --mode-label gpu-vllm \
    --out "$R/latency_${key}.jsonl" "$@" 2>&1 \
    | grep -vE "INFO|BFCArena|Allocated|Extend" | tail -10
  step_end "$key"
  [[ -s "$R/latency_${key}.jsonl" ]] || { echo "row $key produced nothing"; exit 1; }
}

# ---- R2: + vLLM (bf16) -----------------------------------------------------
run_row r2_vllm baseline

# ---- 4-bit server, then R3 -------------------------------------------------
note "vLLM: 4-bit"
step_start
QUANT_MODE=none
if [[ "$RC_AWQ" == "0" && "$LORA_SERVED" == "1" ]]; then
  if start_vllm vllm_awq /workspace/qwen-awq --served-model-name base \
       --enable-lora --lora-modules "hindi=$ADAPTER" --max-lora-rank 8 \
     && smoke hindi; then
    QUANT_MODE=awq; MODEL_NAME=hindi
  else
    FALLBACKS+=("awq_lora_failed")
  fi
elif [[ "$RC_AWQ" == "0" && "$MERGE_OK" == "1" ]]; then
  # Merged path cannot use the bf16-calibrated AWQ repo (different weights);
  # fall through to bitsandbytes on the merged model.
  :
fi
if [[ "$QUANT_MODE" == "none" && "$MERGE_OK" == "1" ]]; then
  $PY -m pip install -q bitsandbytes 2>&1 | tail -1
  if start_vllm vllm_bnb "$MERGED" --served-model-name merged \
       --quantization bitsandbytes && smoke merged; then
    QUANT_MODE=bnb; MODEL_NAME=merged
  else
    FALLBACKS+=("bnb_failed")
  fi
fi
step_end vllm_4bit_attempt

if [[ "$QUANT_MODE" != "none" ]]; then
  run_row r3_4bit baseline
else
  echo "  !! no 4-bit configuration worked — R3 skipped, recorded honestly"
  FALLBACKS+=("no_4bit_row")
  # R4/R5 continue against the bf16 server; restart it if the 4-bit attempt
  # tore it down.
  curl -sm2 http://127.0.0.1:8000/health >/dev/null 2>&1 || {
    if [[ "$LORA_SERVED" == "1" ]]; then
      start_vllm vllm_lora2 /workspace/qwen-base --served-model-name base \
        --enable-lora --lora-modules "hindi=$ADAPTER" --max-lora-rank 8 || exit 1
      MODEL_NAME=hindi
    else
      start_vllm vllm_merged2 "$MERGED" --served-model-name merged || exit 1
      MODEL_NAME=merged
    fi
  }
fi

# ---- R4/R5: the streaming optimisations on the final server ----------------
run_row r4_streamasr stream-asr
run_row r5_clausetts clause-tts --wav-out demo/conversation_gpu.wav

# ---- G7 quality cells on the final server ----------------------------------
note "behaviour eval (G7 cells)"
step_start
Q="$QUANT_MODE"; [[ "$Q" == "none" ]] && Q=bf16
$PY python/bench/vllm_behaviour_eval.py --model "$MODEL_NAME" \
  --label "lora_${Q}" --out "$R/behaviour_lora_${Q}.json" 2>&1 | tail -3
if [[ "$LORA_SERVED" == "1" ]]; then
  # Same server answers un-adapted requests under the base name: the base
  # cell costs nothing extra.
  $PY python/bench/vllm_behaviour_eval.py --model base \
    --label "base_${Q}" --out "$R/behaviour_base_${Q}.json" 2>&1 | tail -3
fi
step_end behaviour

kill $VRAM_PID 2>/dev/null

# ---- metrics snapshot + manifest ------------------------------------------
curl -sm5 http://127.0.0.1:8000/metrics 2>/dev/null | grep -E "vllm:" | head -60 \
  > "$R/vllm_metrics.txt" || true

$PY - <<EOF
import json, subprocess
steps = {}
$(for k in "${!STEP_S[@]}"; do echo "steps['$k'] = ${STEP_S[$k]}"; done)
gpu = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version",
                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
manifest = {
    "gpu": gpu,
    "turns_per_row": $TURNS,
    "corpus": "$CORPUS",
    "base_repo": "$BASE_REPO",
    "lora_served_as_adapter": bool($LORA_SERVED),
    "served_model_name": "$MODEL_NAME",
    "quant_mode": "$QUANT_MODE",
    "merge_ok": bool($MERGE_OK),
    "download_probe_MBps": $DL_MBPS,
    "fallbacks": "${FALLBACKS[*]:-}".split(),
    "step_seconds": steps,
    "versions": {
        "vllm": subprocess.run(["$PY","-c","import vllm;print(vllm.__version__)"],
                               capture_output=True, text=True).stdout.strip(),
        "torch": subprocess.run(["$PY","-c","import torch;print(torch.__version__)"],
                                capture_output=True, text=True).stdout.strip(),
    },
}
open("$MANIFEST","w").write(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
EOF

note "done — artifacts in $R"
ls -la "$R"
