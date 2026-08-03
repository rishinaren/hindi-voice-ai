#!/usr/bin/env bash
# Runs ON the rented GPU box. Closes G6 (vLLM) and G8 (custom kernel), and
# produces the Mode-A latency numbers for G3/G5.
#
# Invoked by scripts/gpu/provision.sh over SSH. Safe to run by hand on any
# CUDA machine — it only assumes nvidia-smi, python3 and network access.
#
# Deliberately ordered cheapest-first, because the watchdog may cut this short
# and the earlier steps are the ones that unblock the most gates:
#   1. kernel numerics    (~2 min)  — G8 correctness, 10 currently-skipped tests
#   2. kernel microbench  (~3 min)  — G8 speed vs the framework op
#   3. vLLM + LoRA serve  (~6 min)  — G6
#   4. Mode-A latency     (~15 min) — G3 / G5

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
REPO="$(pwd)"

echo "=============================================================="
echo " GPU GATES — $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "=============================================================="
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv

echo
echo "── 0. environment ──────────────────────────────────────────"
python3 -m pip install -q --upgrade pip
python3 -m pip install -q numpy soundfile huggingface_hub
python3 -c "import torch; print(f'  torch {torch.__version__}  cuda={torch.cuda.is_available()}  {torch.cuda.get_device_name(0)}')"

echo
echo "── 1. kernel numerics (G8 correctness) ─────────────────────"
python3 -m pip install -q pytest
python3 kernels/build_cuda.py 2>&1 | tail -3
python3 -m pytest kernels/tests -q 2>&1 | tail -6

echo
echo "── 2. kernel microbenchmark (G8 speed) ─────────────────────"
# Shapes chosen to match real decode projections in a 2B model.
python3 kernels/bench.py --shapes 2048x2048 4096x4096 11008x4096 --iters 200 2>&1 | tail -40

echo
echo "── 3. vLLM + LoRA (G6) ─────────────────────────────────────"
# Do NOT `pip install vllm` here. Measured: it did not finish inside a 75-minute
# rental (vLLM pulls a very large dependency tree), which cost a whole run's G6.
# The base image is `vllm/vllm-openai` so vLLM is already present; installing at
# runtime is the slow path and burns billable minutes.
python3 -c "import vllm; print(f'  vllm {vllm.__version__} (from the image)')" 2>/dev/null \
  || python3 -m pip install -q vllm
MODEL="${VLLM_MODEL:-Qwen/Qwen3.5-2B}"
ADAPTER="models/adapters/hindi-voice-lora-peft"

VLLM_ARGS=(--model "$MODEL" --max-model-len 4096 --gpu-memory-utilization 0.85
           --port 8080)
if [[ -d "$ADAPTER" ]]; then
  # Read the rank from the adapter itself rather than hardcoding it. A
  # --max-lora-rank below the adapter's actual rank makes vLLM refuse to load
  # it, and the error names neither the adapter nor the rank clearly.
  RANK="$(python3 -c "import json;print(json.load(open('$ADAPTER/adapter_config.json'))['r'])" 2>/dev/null || echo 16)"
  VLLM_ARGS+=(--enable-lora --lora-modules "hindi=$ADAPTER" --max-lora-rank "$RANK")
  echo "  serving WITH the LoRA adapter (rank $RANK)"
  # Known risk, stated up front: this adapter targets some of Qwen3.5's hybrid
  # blocks (in_proj_a / in_proj_z / out_proj) as well as the usual attention and
  # MLP projections. vLLM's LoRA support covers the standard projections; if it
  # rejects the unusual ones, fall back to serving the base model and SAY SO
  # rather than silently dropping the adapter.
  echo "  target modules: $(python3 -c "import json;print(','.join(json.load(open('$ADAPTER/adapter_config.json'))['target_modules']))" 2>/dev/null)"
else
  echo "  no PEFT adapter at $ADAPTER — serving the base model."
  echo "  (convert the MLX adapter first: python python/lora/convert_adapter.py)"
fi

nohup python3 -m vllm.entrypoints.openai.api_server "${VLLM_ARGS[@]}" \
  > /tmp/vllm.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

# 6 minutes was not enough and cost a whole rental. vLLM's cold start is
# model download + weight load + CUDA graph capture, and on a fresh instance
# that is comfortably 8-12 minutes for a 2B model. Wait 15, and print what it
# is actually doing every 30 s so a stall is distinguishable from progress —
# a silent dot-loop tells you nothing when it expires.
echo "  waiting for vLLM (up to 15 min; cold start is download + load + graph capture)"
VLLM_UP=0
for i in $(seq 1 180); do
  if curl -s -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1; then
    VLLM_UP=1; echo "  vLLM ready after $((i*5))s"; break
  fi
  if (( i % 6 == 0 )); then
    echo "    [$((i*5))s] $(tail -1 /tmp/vllm.log 2>/dev/null | cut -c1-110)"
  fi
  sleep 5
done
if [[ "$VLLM_UP" != "1" ]]; then
  echo "  vLLM did not come up. Last 15 lines:"
  tail -15 /tmp/vllm.log 2>/dev/null | sed 's/^/    /'
  echo "  skipping Mode-A latency (G3/G5)."
fi
curl -s http://127.0.0.1:8080/v1/models | head -c 400; echo

echo
echo "── 4. Mode-A latency (G3 / G5) ─────────────────────────────"
if [[ "${VLLM_UP:-0}" != "1" ]]; then
  echo "  skipped — vLLM never became healthy."
else
# The same probe used for the CPU path, pointed at vLLM. Identical prompts and
# identical metric definitions, so the two modes are directly comparable.
# Name the LoRA module when one is loaded — that is what makes this G6 ("vLLM
# serves the LoRA in the measured path") rather than just "vLLM works".
PROBE_MODEL="$MODEL"
[[ -d "$ADAPTER" ]] && PROBE_MODEL="hindi"
echo "  probing model: $PROBE_MODEL"
python3 python/bench/llamacpp_probe.py \
  --url http://127.0.0.1:8080/v1/chat/completions --model "$PROBE_MODEL" \
  --n 30 2>&1 | tail -20
fi

echo
echo "── results written to bench/raw/ ───────────────────────────"
ls -la bench/raw/*.json 2>/dev/null | tail -6
echo
echo "Fetch them with the rsync in provision.sh, then rerun:"
echo "  python python/bench/aggregate.py"
