#!/usr/bin/env bash
# Mode B server: llama.cpp, Q4_K_M, **CPU only**, offline-capable.
#
# `-ngl 0` is the load-bearing flag. Homebrew's llama.cpp is built with Metal
# support, so without it llama-server silently offloads every layer to the
# Apple GPU — and the "runs on a laptop with no GPU" claim would be false while
# every log line still looked fine. `-ngl 0` keeps all 28 layers on the CPU.
# `scripts/offline_test.sh` re-verifies this at runtime rather than trusting it.
#
# Usage:
#   scripts/serve_cpu.sh [--lora path/to/adapter.gguf] [--port 8080]

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

MODEL="${MODEL:-$REPO_ROOT/models/gguf/Qwen3.5-2B-Q4_K_M.gguf}"
PORT="${PORT:-8080}"
THREADS="${THREADS:-$(sysctl -n hw.perflevel0.logicalcpu 2>/dev/null || sysctl -n hw.logicalcpu)}"
CTX="${CTX:-4096}"
LORA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lora) LORA_ARGS+=(--lora "$2"); shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }

echo "── Mode B (CPU-only) llama.cpp server ──────────────────────"
echo "  model   : $(basename "$MODEL") ($(du -h "$MODEL" | cut -f1))"
echo "  threads : $THREADS   (performance cores only — the M3's efficiency"
echo "            cores slow llama.cpp down rather than speeding it up)"
echo "  ctx     : $CTX"
echo "  gpu     : DISABLED (-ngl 0)"
if [[ ${#LORA_ARGS[@]:-0} -gt 0 ]]; then echo "  lora    : ${LORA_ARGS[1]}"; fi
echo

# NB: macOS ships bash 3.2, where `"${ARR[@]}"` on an *empty* array is an
# unbound-variable error under `set -u`. The `${ARR[@]+...}` guard is the
# portable way to expand-if-set; plain "${ARR[@]}" works on bash 4+ only.
exec llama-server \
  -m "$MODEL" \
  ${LORA_ARGS[@]+"${LORA_ARGS[@]}"} \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 0 \
  -c "$CTX" \
  -t "$THREADS" \
  --batch-size 512 \
  --ubatch-size 512 \
  --cache-reuse 256 \
  --no-webui \
  --metrics
