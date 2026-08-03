#!/usr/bin/env bash
# Full measurement harness: runs every ablation row and regenerates the tables.
#
# Measurement hygiene, because §7 lives or dies on it:
#   * `caffeinate -i` — a sleeping machine mid-run silently corrupts a run.
#   * Rows run back-to-back in one session, on one machine, with one server
#     process, so the only thing differing between rows is the configuration.
#   * A warm-up pass precedes every row so model load and ORT graph setup are
#     never charged to turn #1.
#   * The MacBook Air M3 is fanless and throttles. Rows are run in a fixed
#     order and that order is reported, because a later row runs on a hotter
#     machine — which biases AGAINST the optimised configurations, since they
#     come last. Stated rather than hidden.
#
# Usage:  scripts/run_bench.sh [--turns 50] [--corpus synth_convo]

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
PY="$REPO_ROOT/.venv/bin/python"
BIN="$REPO_ROOT/rust/orchestrator/target/release/hindi-voice-orchestrator"

TURNS="${TURNS:-50}"
CORPUS="${CORPUS:-synth_convo}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --turns) TURNS="$2"; shift 2 ;;
    --corpus) CORPUS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

RESULTS="$REPO_ROOT/bench/results"
mkdir -p "$RESULTS" "$REPO_ROOT/demo"

[[ -x "$BIN" ]] || { echo "build first: (cd rust/orchestrator && cargo build --release)"; exit 1; }

echo "── starting services ───────────────────────────────────────"
pkill -f llama-server 2>/dev/null; pkill -f tts_service 2>/dev/null; sleep 2
nohup bash scripts/serve_cpu.sh > "$REPO_ROOT/logs/llama_server.log" 2>&1 &
nohup "$PY" -u python/tts_service.py --port 8090 > "$REPO_ROOT/logs/tts_service.log" 2>&1 &

for i in $(seq 1 90); do
  a=$(curl -s -m 2 http://127.0.0.1:8080/health 2>/dev/null | grep -c ok || true)
  b=$(curl -s -m 2 http://127.0.0.1:8090/health 2>/dev/null | grep -c ok || true)
  [[ "$a" == "1" && "$b" == "1" ]] && { echo "  both services healthy after ${i}0s"; break; }
  sleep 2
done

run_row () {
  local key="$1" ablation="$2"
  echo
  echo "── ablation row: $key ($ablation) ──────────────────────────"
  caffeinate -i env RUST_LOG=error "$BIN" replay \
      --audio-dir "data/replay/$CORPUS" \
      --turns "$TURNS" \
      --ablation "$ablation" \
      --out "$RESULTS/latency_${key}.jsonl" \
      2>&1 | grep -vE "INFO|BFCArena|Allocated|Extend" | tail -18
}

# Fresh files each run; the aggregator reads whatever is present.
rm -f "$RESULTS"/latency_*.jsonl

run_row baseline    baseline
run_row promptcache prompt-cache
run_row streamasr   stream-asr
run_row clausetts   clause-tts

echo
echo "── demo artifact: optimised conversation ───────────────────"
# Filename says cpu_optimised, NOT conversation_gpu. It was conversation_gpu.wav
# until it was noticed that this script has only ever run on CPU — the name was
# a leftover from the original Mode A / Mode B split. An artifact labelled "gpu"
# that was produced on a laptop CPU is the kind of thing that destroys a
# portfolio's credibility in one question.
caffeinate -i env RUST_LOG=error "$BIN" replay \
    --audio-dir "data/replay/$CORPUS" --turns 12 --ablation clause-tts \
    --out "$RESULTS/latency_demo.jsonl" \
    --wav-out "$REPO_ROOT/demo/conversation_cpu_optimised.wav" \
    2>&1 | tail -4

echo
"$PY" python/bench/aggregate.py --results "$RESULTS"
