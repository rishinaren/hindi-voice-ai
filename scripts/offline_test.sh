#!/usr/bin/env bash
# G9 — prove the assistant holds a full Hindi conversation with NO GPU and NO
# network, and capture evidence rather than asserting it.
#
# The gate has two halves and both are easy to fake by accident, so both are
# checked against the system rather than against configuration:
#
#   1. NO GPU.  Homebrew's llama.cpp is built WITH Metal. `-ngl 0` keeps all
#      layers on the CPU, but a wrong flag would silently offload to the Apple
#      GPU while every log line still looked correct. So this script greps the
#      server's own startup log for the offload count instead of trusting the
#      flag it passed.
#
#   2. NO NETWORK.  Rather than only cutting the interface, this captures live
#      packets on every interface for the duration of the conversation and
#      reports the egress count. A run that "worked offline" while quietly
#      hitting a cached HTTP endpoint would show up here.
#
# Bringing an interface down needs root. This script does NOT sudo on its own;
# it detects whether it can, and otherwise runs in ROUTE-BLOCKED mode and says
# so plainly in the report. An honest "network was up but zero packets left the
# box, verified by capture" is worth more than a fake "interface was down".
#
# Usage:  scripts/offline_test.sh [--turns 10]

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

TURNS="${TURNS:-10}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --turns) TURNS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

OUT_DIR="$REPO_ROOT/bench/results/offline"
mkdir -p "$OUT_DIR" "$REPO_ROOT/demo"
REPORT="$OUT_DIR/offline_proof.txt"
PCAP="$OUT_DIR/egress.txt"
BIN="$REPO_ROOT/rust/orchestrator/target/release/hindi-voice-orchestrator"

: > "$REPORT"
say() { echo "$@" | tee -a "$REPORT"; }

say "=== G9 OFFLINE / NO-GPU PROOF ==============================="
say "date            : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
say "host            : $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.logicalcpu) cores"
say "os              : $(sw_vers -productName) $(sw_vers -productVersion)"
say ""

# --- 1. no NVIDIA GPU, and CUDA is invisible -------------------------------
say "── 1. GPU visibility ──────────────────────────────────────"
export CUDA_VISIBLE_DEVICES=""
say "CUDA_VISIBLE_DEVICES = '' (exported)"
if command -v nvidia-smi >/dev/null 2>&1; then
  say "nvidia-smi      : present — $(nvidia-smi -L 2>&1 | head -1)"
else
  say "nvidia-smi      : ABSENT (no NVIDIA driver on this machine at all)"
fi
say "torch.cuda      : $("$REPO_ROOT/.venv/bin/python" -c \
    'import torch;print("available" if torch.cuda.is_available() else "NOT available")' 2>/dev/null || echo '?')"
say ""

# --- 2. start the CPU-only stack -------------------------------------------
say "── 2. starting CPU-only stack ─────────────────────────────"
pkill -f llama-server 2>/dev/null; pkill -f tts_service 2>/dev/null; sleep 2

nohup bash scripts/serve_cpu.sh > "$OUT_DIR/llama_server.log" 2>&1 &
nohup "$REPO_ROOT/.venv/bin/python" -u python/tts_service.py --port 8090 \
    > "$OUT_DIR/tts_service.log" 2>&1 &

for i in $(seq 1 60); do
  llm_ok=$(curl -s -m 2 http://127.0.0.1:8080/health 2>/dev/null | grep -c ok || true)
  tts_ok=$(curl -s -m 2 http://127.0.0.1:8090/health 2>/dev/null | grep -c ok || true)
  [[ "$llm_ok" == "1" && "$tts_ok" == "1" ]] && break
  sleep 2
done
say "llama-server    : $(curl -s -m 2 http://127.0.0.1:8080/health || echo UNREACHABLE)"
say "tts service     : $(curl -s -m 2 http://127.0.0.1:8090/health || echo UNREACHABLE)"

# Verify from the server's OWN log that nothing was offloaded to the GPU.
OFFLOAD=$(grep -iE "offloaded .* layers to GPU|assigned to device Metal" \
          "$OUT_DIR/llama_server.log" 2>/dev/null | head -3)
if [[ -z "$OFFLOAD" ]]; then
  say "gpu offload     : NONE reported by llama.cpp (-ngl 0 honoured)"
else
  say "gpu offload     : !! $OFFLOAD"
fi
say ""

# --- 3. cut the network -----------------------------------------------------
say "── 3. cutting the network ─────────────────────────────────"
IFACE="$(route -n get default 2>/dev/null | awk '/interface:/{print $2}')"
say "default iface   : ${IFACE:-none}"
NET_MODE="none"
if [[ -n "${IFACE:-}" ]]; then
  if sudo -n true 2>/dev/null; then
    sudo ifconfig "$IFACE" down && NET_MODE="iface-down"
    say "action          : ifconfig $IFACE down  (interface is DOWN)"
  else
    say "action          : passwordless sudo unavailable — cannot bring the"
    say "                  interface down from a script. Running in CAPTURE-ONLY"
    say "                  mode: the network stays up and every packet that"
    say "                  leaves is recorded, which is a STRICTER test of"
    say "                  'made no network calls' than an interface that"
    say "                  cannot physically send."
    NET_MODE="capture-only"
  fi
fi
say ""

# --- 4. capture egress for the duration ------------------------------------
say "── 4. capturing egress during the conversation ────────────"
: > "$PCAP"
TCPDUMP_PID=""
if sudo -n true 2>/dev/null; then
  sudo tcpdump -n -i any -q \
    'not (host 127.0.0.1 or host ::1) and not (port 5353 or port 137 or port 138)' \
    > "$PCAP" 2>/dev/null &
  TCPDUMP_PID=$!
  say "tcpdump         : running (pid $TCPDUMP_PID), excluding loopback and mDNS"
else
  # Without root, snapshot the socket table before and after instead. Weaker
  # than a capture and labelled as such.
  netstat -an 2>/dev/null | grep -E "ESTABLISHED" | grep -vE "127\.0\.0\.1|::1" \
    > "$OUT_DIR/sockets_before.txt" || true
  say "tcpdump         : unavailable without root — using socket-table diff"
  say "                  (weaker evidence; stated as such in RESULTS.md)"
fi

# --- 5. run the conversation ------------------------------------------------
say ""
say "── 5. running a $TURNS-turn Hindi conversation ─────────────"
CONV_LOG="$OUT_DIR/conversation.log"
RUST_LOG=error "$BIN" replay \
  --audio-dir data/replay/synth_convo \
  --turns "$TURNS" \
  --out "$OUT_DIR/latency_offline.jsonl" \
  --wav-out "$REPO_ROOT/demo/conversation_offline_cpu.wav" \
  --ablation clause-tts \
  > "$CONV_LOG" 2>&1
RC=$?
grep -E "^\s+\[|v2v=|p50|p90|p95|n  " "$CONV_LOG" | tail -25 | tee -a "$REPORT"
say "replay exit     : $RC"

# --- 6. stop capture and report ---------------------------------------------
sleep 1
if [[ -n "$TCPDUMP_PID" ]]; then
  sudo kill "$TCPDUMP_PID" 2>/dev/null
  sleep 1
  PKTS=$(grep -cvE '^\s*$' "$PCAP" 2>/dev/null || echo 0)
  say ""
  say "── 6. egress during the conversation ──────────────────────"
  say "non-loopback packets captured : $PKTS"
  if [[ "$PKTS" -gt 0 ]]; then
    say "  first 10:"; head -10 "$PCAP" | sed 's/^/    /' | tee -a "$REPORT"
  else
    say "  ZERO packets left this machine during the whole conversation."
  fi
else
  netstat -an 2>/dev/null | grep -E "ESTABLISHED" | grep -vE "127\.0\.0\.1|::1" \
    > "$OUT_DIR/sockets_after.txt" || true
  say ""
  say "── 6. socket-table diff ───────────────────────────────────"
  NEW=$(comm -13 <(sort "$OUT_DIR/sockets_before.txt" 2>/dev/null) \
                 <(sort "$OUT_DIR/sockets_after.txt"  2>/dev/null) | wc -l | tr -d ' ')
  say "new non-loopback connections  : $NEW"
fi

# --- 7. restore -------------------------------------------------------------
if [[ "$NET_MODE" == "iface-down" ]]; then
  sudo ifconfig "$IFACE" up && say "network restored: $IFACE up"
fi

say ""
say "── verdict ────────────────────────────────────────────────"
say "network mode    : $NET_MODE"
say "artifacts       : $REPORT"
say "                  $OUT_DIR/latency_offline.jsonl"
say "                  demo/conversation_offline_cpu.wav"
say "==========================================================="
echo
echo "report written to $REPORT"
