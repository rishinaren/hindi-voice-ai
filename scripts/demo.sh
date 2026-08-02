#!/usr/bin/env bash
# Start the CPU stack and run a spoken Hindi conversation.
#
# Mode A (vLLM + CUDA) is unavailable on this machine, so this runs Mode B —
# the offline CPU path — which is the one that actually works here. See
# BLOCKED.md.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
PY="$REPO_ROOT/.venv/bin/python"
BIN="$REPO_ROOT/rust/orchestrator/target/release/hindi-voice-orchestrator"

TURNS="${TURNS:-12}"
CORPUS="${CORPUS:-synth_convo}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --turns) TURNS="$2"; shift 2 ;;
    --corpus) CORPUS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x "$BIN" ]]; then
  echo "building the orchestrator first ..."
  (cd rust/orchestrator && cargo build --release) || exit 1
fi
if [[ ! -f "$REPO_ROOT/models/gguf/Qwen3.5-2B-Q4_K_M.gguf" ]]; then
  echo "models missing — run: make models" >&2; exit 1
fi

echo "── starting services ───────────────────────────────────────"
pkill -f llama-server 2>/dev/null; pkill -f tts_service 2>/dev/null; sleep 2
mkdir -p logs demo
nohup bash scripts/serve_cpu.sh > logs/llama_server.log 2>&1 &
nohup "$PY" -u python/tts_service.py --port 8090 > logs/tts_service.log 2>&1 &

printf "  waiting for services"
for i in $(seq 1 90); do
  a=$(curl -s -m 2 http://127.0.0.1:8080/health 2>/dev/null | grep -c ok || true)
  b=$(curl -s -m 2 http://127.0.0.1:8090/health 2>/dev/null | grep -c ok || true)
  [[ "$a" == "1" && "$b" == "1" ]] && { echo " ready"; break; }
  printf "."; sleep 2
done
echo

"$BIN" check
echo

echo "── $TURNS-turn Hindi conversation ──────────────────────────"
RUST_LOG=error "$BIN" replay \
  --audio-dir "data/replay/$CORPUS" \
  --turns "$TURNS" \
  --ablation clause-tts \
  --out bench/results/latency_demo.jsonl \
  --wav-out demo/conversation_cpu.wav \
  2>&1 | grep -vE "INFO|BFCArena|Allocated|Extend"

echo
echo "listen:  afplay demo/conversation_cpu.wav"
