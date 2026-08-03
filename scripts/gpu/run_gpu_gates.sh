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
           --port 8080 --disable-log-requests)
if [[ -d "$ADAPTER" ]]; then
  VLLM_ARGS+=(--enable-lora --lora-modules "hindi=$ADAPTER" --max-lora-rank 16)
  echo "  serving WITH the LoRA adapter"
else
  echo "  no PEFT adapter at $ADAPTER — serving the base model."
  echo "  (convert the MLX adapter first: python python/lora/convert_adapter.py)"
fi

nohup python3 -m vllm.entrypoints.openai.api_server "${VLLM_ARGS[@]}" \
  > /tmp/vllm.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

echo -n "  waiting for vLLM"
for i in $(seq 1 90); do
  curl -s -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && { echo " ready"; break; }
  echo -n "."; sleep 4
done
curl -s http://127.0.0.1:8080/v1/models | head -c 400; echo

echo
echo "── 4. Mode-A latency (G3 / G5) ─────────────────────────────"
# The same probe used for the CPU path, pointed at vLLM. Identical prompts and
# identical metric definitions, so the two modes are directly comparable.
python3 python/bench/llamacpp_probe.py \
  --url http://127.0.0.1:8080/v1/chat/completions --n 30 2>&1 | tail -20

echo
echo "── results written to bench/raw/ ───────────────────────────"
ls -la bench/raw/*.json 2>/dev/null | tail -6
echo
echo "Fetch them with the rsync in provision.sh, then rerun:"
echo "  python python/bench/aggregate.py"
