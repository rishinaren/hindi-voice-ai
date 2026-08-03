#!/usr/bin/env bash
# Rent an RTX 4090 on Vast.ai, run the GPU gates, destroy it. Never leave it up.
#
# §5 of the brief is strict about rentals and this script follows it literally:
#
#   * "Write the destroy command *before* the create command."  The destroy trap
#     is installed before anything is created, so every exit path — success,
#     failure, Ctrl-C, or the watchdog — destroys the instance.
#   * "Every rental script must have a watchdog: hard-kill and destroy the
#     instance after a wall-clock timeout you set in advance."  See MAX_MINUTES.
#   * "Before any rental, write the projected cost of that job to the ledger."
#     Appended to BUDGET.md before the instance is created, and the actual cost
#     is appended after it is destroyed.
#
# Belt and braces beyond that: Vast.ai bills per second and auto-stops instances
# when the account balance hits zero, so a $5 deposit is itself a hard ceiling
# even if this script is killed with SIGKILL and the trap never fires.
#
# Usage:
#   export VAST_API_KEY=...
#   scripts/gpu/provision.sh [--max-minutes 90] [--max-price 0.40] [--dry-run]

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
REPO_ROOT="$(pwd)"

MAX_MINUTES="${MAX_MINUTES:-90}"
MAX_PRICE="${MAX_PRICE:-0.40}"       # $/hr ceiling; §5 targets ~$0.29-0.40
GPU_NAME="${GPU_NAME:-RTX_4090}"
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-minutes) MAX_MINUTES="$2"; shift 2 ;;
    --max-price)   MAX_PRICE="$2"; shift 2 ;;
    --gpu)         GPU_NAME="$2"; shift 2 ;;
    --dry-run)     DRY_RUN=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${VAST_API_KEY:-}" ]]; then
  cat >&2 <<'EOF'
VAST_API_KEY is not set.

  1. https://cloud.vast.ai/billing/      -> add credit (minimum $5)
  2. https://cloud.vast.ai/manage-keys/  -> +New -> copy the key (shown once)
  3. export VAST_API_KEY='...'

See BLOCKED.md BLOCK-1.
EOF
  exit 1
fi

command -v vastai >/dev/null 2>&1 || {
  echo "installing the vastai CLI into the repo venv ..."
  "$REPO_ROOT/.venv/bin/pip" install -q vastai
  export PATH="$REPO_ROOT/.venv/bin:$PATH"
}

LEDGER="$REPO_ROOT/BUDGET.md"
LOGDIR="$REPO_ROOT/logs/gpu"; mkdir -p "$LOGDIR"
STAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# The API key is written to the CLI's own config, never echoed and never logged.
vastai set api-key "$VAST_API_KEY" >/dev/null 2>&1

echo "── searching for an interruptible $GPU_NAME under \$$MAX_PRICE/hr ──"
OFFERS="$(vastai search offers \
  "reliability > 0.98 num_gpus=1 gpu_name=$GPU_NAME dph_total < $MAX_PRICE \
   cuda_vers >= 12.1 inet_down > 200 disk_space > 40" \
  --order 'dph_total' --raw 2>/dev/null)"

OFFER_ID="$("$REPO_ROOT/.venv/bin/python" - <<'PY' <<<"$OFFERS"
import json, sys
try:
    offers = json.load(sys.stdin)
except Exception:
    sys.exit(0)
if offers:
    o = offers[0]
    print(f"{o['id']} {o['dph_total']:.4f} {o.get('gpu_name','?')} {o.get('cuda_max_good','?')}")
PY
)"

if [[ -z "$OFFER_ID" ]]; then
  echo "no offers matched. Try --max-price 0.60 or --gpu RTX_3090" >&2
  exit 1
fi
read -r ID PRICE GPU CUDA <<<"$OFFER_ID"
PROJECTED="$("$REPO_ROOT/.venv/bin/python" -c "print(f'{$PRICE * $MAX_MINUTES / 60:.2f}')")"

echo "  offer      : $ID"
echo "  gpu        : $GPU (CUDA $CUDA)"
echo "  price      : \$$PRICE/hr"
echo "  watchdog   : $MAX_MINUTES min"
echo "  PROJECTED  : \$$PROJECTED  (worst case, full watchdog)"

# ---- ledger entry BEFORE creating anything (§5) ---------------------------
{
  echo "| — | $STAMP | vast.ai | $GPU (offer $ID) | \$$PRICE | **PROJECTED** for a ${MAX_MINUTES}-min job, watchdog-capped | \$$PROJECTED | (pending) |"
} >> "$LEDGER"
echo "  ledger     : projection appended to BUDGET.md"

if [[ "$DRY_RUN" == "1" ]]; then
  echo; echo "--dry-run: nothing was created."; exit 0
fi

# ---- the destroy path, written BEFORE the create (§5) ---------------------
INSTANCE_ID=""
destroy() {
  local rc=$?
  if [[ -n "$INSTANCE_ID" ]]; then
    echo
    echo "── destroying instance $INSTANCE_ID ──────────────────────────"
    vastai destroy instance "$INSTANCE_ID" 2>&1 | tail -2
    for i in 1 2 3; do
      sleep 4
      if ! vastai show instances --raw 2>/dev/null | grep -q "\"id\": $INSTANCE_ID,"; then
        echo "  confirmed destroyed."; break
      fi
      echo "  still listed, retrying destroy ($i/3) ..."
      vastai destroy instance "$INSTANCE_ID" >/dev/null 2>&1
    done
    local ended; ended="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local mins=$(( ( $(date +%s) - START_EPOCH ) / 60 ))
    local actual; actual="$("$REPO_ROOT/.venv/bin/python" -c "print(f'{$PRICE * $mins / 60:.2f}')")"
    echo "| — | $ended | vast.ai | $GPU (instance $INSTANCE_ID) | \$$PRICE | destroyed after ${mins} min | \$$actual | (update running total) |" >> "$LEDGER"
    echo "  ledger: actual \$$actual for ${mins} min appended to BUDGET.md"
  fi
  exit $rc
}
trap destroy EXIT INT TERM

echo
echo "── creating instance ───────────────────────────────────────"
START_EPOCH=$(date +%s)
CREATE="$(vastai create instance "$ID" \
  --image pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel \
  --disk 40 --ssh --direct \
  --onstart-cmd 'touch /root/.ready' --raw 2>&1)"
INSTANCE_ID="$(echo "$CREATE" | "$REPO_ROOT/.venv/bin/python" -c \
  'import json,sys
try: print(json.load(sys.stdin).get("new_contract",""))
except Exception: pass')"

if [[ -z "$INSTANCE_ID" ]]; then
  echo "create failed:"; echo "$CREATE" | tail -5; exit 1
fi
echo "  instance   : $INSTANCE_ID"

# ---- watchdog: hard-kill after the wall-clock budget ----------------------
( sleep $((MAX_MINUTES * 60))
  echo; echo "!! WATCHDOG FIRED after ${MAX_MINUTES} min — destroying $INSTANCE_ID"
  vastai destroy instance "$INSTANCE_ID" >/dev/null 2>&1
  kill -TERM $$ 2>/dev/null ) &
WATCHDOG=$!
trap 'kill $WATCHDOG 2>/dev/null; destroy' EXIT INT TERM

echo "  watchdog   : armed (pid $WATCHDOG, ${MAX_MINUTES} min)"
echo
echo "── waiting for SSH ─────────────────────────────────────────"
for i in $(seq 1 60); do
  SSH_URL="$(vastai ssh-url "$INSTANCE_ID" 2>/dev/null)"
  [[ "$SSH_URL" == ssh://* ]] && { echo "  $SSH_URL"; break; }
  sleep 10
done
[[ "$SSH_URL" == ssh://* ]] || { echo "instance never became reachable" >&2; exit 1; }

HOST="$(echo "$SSH_URL" | sed -E 's|ssh://[^@]+@([^:]+):.*|\1|')"
PORT="$(echo "$SSH_URL" | sed -E 's|.*:([0-9]+)$|\1|')"
SSH="ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@$HOST"

echo
echo "── running the GPU gates ───────────────────────────────────"
$SSH 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv' 2>&1 | tail -3

echo "  uploading repo ..."
rsync -az -e "ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null" \
  --exclude '.venv' --exclude 'models' --exclude 'target' --exclude '.git' \
  --exclude 'data/fleurs_hi/audio' \
  "$REPO_ROOT/" "root@$HOST:/workspace/voice/" 2>&1 | tail -2

$SSH 'bash /workspace/voice/scripts/gpu/run_gpu_gates.sh' 2>&1 | tee "$LOGDIR/gpu_gates.log"

echo "  fetching results ..."
rsync -az -e "ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null" \
  "root@$HOST:/workspace/voice/bench/raw/" "$REPO_ROOT/bench/raw/" 2>&1 | tail -2

echo
echo "── done. the EXIT trap will now destroy the instance. ──────"
