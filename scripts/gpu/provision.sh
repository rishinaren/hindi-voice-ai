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
# A deposit is NOT a spending ceiling, contrary to the obvious assumption.
# Vast.ai's own billing page states: at $0 balance "your instances stop but
# aren't destroyed—and storage charges keep accruing", and the balance can go
# negative. On top of that, Auto Top-Up is enabled by default and will recharge
# the card. So the only real protection is destroying the instance, which is
# what the trap and the watchdog below exist to guarantee. Disabling Auto
# Top-Up at https://cloud.vast.ai/billing/ is strongly recommended alongside.
#
# Usage — preferred (the key never enters this repo or an env var):
#   vastai set api-key <your-key>     # once, in your own shell
#   scripts/gpu/provision.sh [--max-minutes 90] [--max-price 0.40] [--dry-run]

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
REPO_ROOT="$(pwd)"

MAX_MINUTES="${MAX_MINUTES:-90}"
MAX_PRICE="${MAX_PRICE:-0.40}"       # $/hr ceiling; §5 targets ~$0.29-0.40
# Minimum host CUDA/driver version. 12.1 was too permissive and cost a run: a
# host advertising "CUDA 13.2" turned out to have a 12.2 DRIVER (12020), and the
# vllm/vllm-openai image ships CUDA 13.0. The container's forward-compat libs
# then fail with:
#   CUDA error 804: forward compatibility was attempted on non supported HW
# The image needs a driver at least as new as its own toolkit, so filter on it.
MIN_CUDA="${MIN_CUDA:-12.8}"
# Minimum UPLOAD bandwidth (Mbit/s). The filter used to constrain only
# inet_down, which is backwards for this workload: the expensive network step is
# pushing the repo and a LoRA adapter TO the instance. Sorting purely on price
# then picked a host with a ~6 KB/s uplink — 1.8 MB of a 5.6 MB adapter in five
# minutes — and the rental expired before vLLM could start. Cheapest is not
# usable if you cannot get your files there.
MIN_UP="${MIN_UP:-100}"
GPU_NAME="${GPU_NAME:-RTX_4090}"
# What to run on the instance and what to bring home. Defaults preserve the
# original G8 kernel-gates behaviour; the Mode A campaign overrides both.
REMOTE_SCRIPT="${REMOTE_SCRIPT:-scripts/gpu/run_gpu_gates.sh}"
FETCH_PAIRS=()
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-minutes) MAX_MINUTES="$2"; shift 2 ;;
    --max-price)   MAX_PRICE="$2"; shift 2 ;;
    --gpu)         GPU_NAME="$2"; shift 2 ;;
    --script)      REMOTE_SCRIPT="$2"; shift 2 ;;
    --fetch)       FETCH_PAIRS+=("$2"); shift 2 ;;   # remote_rel:local_rel, repeatable
    --dry-run)     DRY_RUN=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[[ ${#FETCH_PAIRS[@]} -eq 0 ]] && FETCH_PAIRS=("bench/raw:bench/raw")

command -v vastai >/dev/null 2>&1 || {
  if [[ ! -x "$REPO_ROOT/.venv/bin/vastai" ]]; then
    echo "installing the vastai CLI into the repo venv ..."
    "$REPO_ROOT/.venv/bin/pip" install -q vastai
  fi
  export PATH="$REPO_ROOT/.venv/bin:$PATH"
}

# Credential resolution, in order of preference:
#
#   1. A key already stored in the vastai CLI's own config. This is the
#      preferred path: the operator runs `vastai set api-key <key>` once in
#      their own shell and the secret never enters this script, this repo, an
#      environment variable, or any log. §3 forbids printing or committing a
#      credential, and the surest way to honour that is never to hold one.
#   2. VAST_API_KEY from the environment, for CI.
#
# Either way the value is never echoed.
#
# IMPORTANT: `vastai` exits 0 even when unauthenticated — `vastai show user`
# prints "Failed with error 403: This action requires login." and still returns
# status 0. So an exit-code probe is a FALSE POSITIVE and this script would sail
# past it and try to create an instance. The payload has to be inspected.
# (`search offers` is public and works unauthenticated, so a successful search
# proves nothing about auth either.)
# A FUNCTION, not a string. `HELPER="$REPO_ROOT/... $REPO_ROOT/..."` then `$HELPER`
# word-splits on the space in this repo's path ("voice proj") and tries to exec
# "/Users/rishi/Downloads/proj/voice". Same class of bug bit check_env.sh in P0.
helper() {
  "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/scripts/gpu/_vast_helpers.py" "$@"
}

auth_ok() {
  local out
  out="$(vastai show user --raw 2>&1)" || return 1
  # Match the CLI's actual error shapes, never bare numbers: a `*"401"*`
  # pattern here rejected a perfectly authenticated account because some
  # numeric id in the user payload happened to contain the digits 401. Same
  # failure class as D-024 — a guard firing on a pattern instead of the thing
  # the pattern was meant to detect.
  case "$out" in
    *"requires login"*|*"Failed with error 40"*|*"Unauthorized"*) return 1 ;;
  esac
  printf '%s' "$out" | helper auth-check
}

report_balance() {
  vastai show user --raw 2>/dev/null | helper balance
}

if auth_ok; then
  echo "  auth       : key already stored in the vastai CLI"
elif [[ -n "${VAST_API_KEY:-}" ]]; then
  vastai set api-key "$VAST_API_KEY" >/dev/null 2>&1
  auth_ok || { echo "VAST_API_KEY was set but rejected by the API." >&2; exit 1; }
  echo "  auth       : VAST_API_KEY from the environment"
else
  cat >&2 <<'EOF'
No Vast.ai credential found.

Run this ONCE in your own terminal (the key stays on your machine):

    vastai set api-key <your-key>

Get a key at https://cloud.vast.ai/manage-keys/ -> +New (shown once).
Add credit at https://cloud.vast.ai/billing/ (minimum $5).

See BLOCKED.md BLOCK-1.
EOF
  exit 1
fi
report_balance

# ---- preflight: an SSH key must exist BEFORE we rent anything --------------
#
# Learned the expensive way. The first rental attempt created an instance,
# failed to SSH into it ("Connection refused", then no key to offer), and billed
# for the privilege. An account with zero registered SSH keys cannot use *any*
# instance, so checking costs nothing and must happen before `create`.
SSH_KEY_COUNT="$(vastai show ssh-keys --raw 2>/dev/null | "$REPO_ROOT/.venv/bin/python" -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print(0); sys.exit()
ks = d if isinstance(d, list) else d.get("ssh_keys", [])
print(len(ks))' 2>/dev/null || echo 0)"

if [[ "${SSH_KEY_COUNT:-0}" == "0" ]]; then
  cat >&2 <<'EOF'

No SSH key is registered on this Vast.ai account, so no instance would accept a
connection. Refusing to rent something unusable.

Register your public key (it is not a secret):

    vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"

or paste it at https://cloud.vast.ai/manage-keys/ under SSH Keys.
EOF
  exit 1
fi
echo "  ssh keys   : $SSH_KEY_COUNT registered"

LEDGER="$REPO_ROOT/BUDGET.md"
LOGDIR="$REPO_ROOT/logs/gpu"; mkdir -p "$LOGDIR"
STAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "── searching for an interruptible $GPU_NAME under \$$MAX_PRICE/hr ──"
# `geolocation notin [CN,HK]`: two separate rentals landed on CN hosts whose
# *measured* throughput to this machine was ~6-130 KB/s despite advertised
# hundreds of Mbit/s. The measured probe catches them, but each bad draw costs
# ~4 minutes and a few cents; excluding the region that produced both burns
# cuts the redraw loop. The probe stays — geography is a prior, not a
# measurement.
# `verified=true`: vast's own datacenter vetting. The unverified cheap pool
# produced attempt 9 — a host that never opened SSH in 20 wall-clock minutes
# and billed $0.43 for it. VERIFIED=any drops the filter if the verified pool
# is empty at this price.
VERIFY_CLAUSE="verified=true"
[[ "${VERIFIED:-true}" == "any" ]] && VERIFY_CLAUSE=""
OFFERS="$(vastai search offers \
  "reliability > 0.98 num_gpus=1 gpu_name=$GPU_NAME dph_total < $MAX_PRICE \
   cuda_vers >= ${MIN_CUDA:-12.8} inet_down > 200 inet_up > ${MIN_UP:-100} \
   disk_space > 40 geolocation notin [CN,HK] $VERIFY_CLAUSE" \
  --order 'dph_total' --raw 2>/dev/null)"

# Hosts that failed a MEASURED probe are excluded from redraws for the rest
# of the session (they are also usually the cheapest listing, which is why
# they keep coming back).
BADLIST="$LOGDIR/bad_hosts.txt"
export BAD_MACHINE_IDS="$( [[ -f "$BADLIST" ]] && paste -sd, - < "$BADLIST" || true )"
[[ -n "$BAD_MACHINE_IDS" ]] && echo "  excluding  : machines [$BAD_MACHINE_IDS] (failed measured probes)"

OFFER_ID="$(printf '%s' "$OFFERS" | helper pick-offer)"

if [[ -z "$OFFER_ID" ]]; then
  echo "no offers matched. Try --max-price 0.60 or --gpu RTX_3090" >&2
  exit 1
fi
read -r ID PRICE GPU CUDA MACHINE <<<"$OFFER_ID"
PROJECTED="$("$REPO_ROOT/.venv/bin/python" -c "print(f'{$PRICE * $MAX_MINUTES / 60:.2f}')")"

echo "  offer      : $ID"
echo "  gpu        : $GPU (CUDA $CUDA)"
echo "  price      : \$$PRICE/hr"
echo "  watchdog   : $MAX_MINUTES min"
echo "  PROJECTED  : \$$PROJECTED  (worst case, full watchdog)"

if [[ "$DRY_RUN" == "1" ]]; then
  # A dry-run is not a rental, so it does not touch the ledger. §5 requires the
  # projection to be written "before any rental"; writing one for a job that
  # will never exist just pollutes an append-only record.
  echo
  echo "--dry-run: nothing was created, ledger untouched."
  exit 0
fi

# ---- ledger entry BEFORE creating anything (§5) ---------------------------
echo "| — | $STAMP | vast.ai | $GPU (offer $ID) | \$$PRICE | **PROJECTED** for a ${MAX_MINUTES}-min job, watchdog-capped | \$$PROJECTED | (pending) |" >> "$LEDGER"
echo "  ledger     : projection appended to BUDGET.md"

# ---- the destroy path, written BEFORE the create (§5) ---------------------
INSTANCE_ID=""
destroy() {
  local rc=$?
  if [[ -n "$INSTANCE_ID" ]]; then
    echo
    echo "── destroying instance $INSTANCE_ID ──────────────────────────"
    vastai destroy instance -y "$INSTANCE_ID" 2>&1 | tail -2
    # The verification must distinguish "the API says it is gone" from "the
    # API is unreachable". During a local network outage the old grep saw an
    # EMPTY instance list, printed "confirmed destroyed", and a $0.33/hr box
    # kept running for an hour. Empty-or-error output is now UNVERIFIED, and
    # says so, loudly.
    VERIFIED=0
    for i in 1 2 3; do
      sleep 4
      LISTED="$(vastai show instances --raw 2>/dev/null | \
        "$REPO_ROOT/.venv/bin/python" -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("api-error"); raise SystemExit
print(sum(1 for x in d if str(x.get("id")) == sys.argv[1]))' "$INSTANCE_ID")"
      case "$LISTED" in
        0) echo "  confirmed destroyed (API listed 0 matching instances)."; VERIFIED=1; break ;;
        api-error|"") echo "  destroy UNVERIFIED (API unreachable) — retrying ($i/3) ..." ;;
        *) echo "  still listed, retrying destroy ($i/3) ..." ;;
      esac
      vastai destroy instance -y "$INSTANCE_ID" >/dev/null 2>&1
    done
    if [[ "$VERIFIED" != "1" ]]; then
      echo "!! DESTROY NOT CONFIRMED for instance $INSTANCE_ID — verify manually:"
      echo "!!   vastai show instances && vastai destroy instance -y $INSTANCE_ID"
    fi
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
  --image "${GPU_IMAGE:-vllm/vllm-openai:latest}" \
  --disk 40 --ssh --direct \
  --onstart-cmd 'touch /root/.ready' --raw 2>&1)"
INSTANCE_ID="$(printf '%s' "$CREATE" | helper instance-id)"

if [[ -z "$INSTANCE_ID" ]]; then
  echo "create failed:"; echo "$CREATE" | tail -5; exit 1
fi
echo "  instance   : $INSTANCE_ID"

# ---- watchdog: hard-kill after the wall-clock budget ----------------------
( sleep $((MAX_MINUTES * 60))
  echo; echo "!! WATCHDOG FIRED after ${MAX_MINUTES} min — destroying $INSTANCE_ID"
  vastai destroy instance -y "$INSTANCE_ID" >/dev/null 2>&1
  kill -TERM $$ 2>/dev/null ) &
WATCHDOG=$!
trap 'kill $WATCHDOG 2>/dev/null; destroy' EXIT INT TERM

echo "  watchdog   : armed (pid $WATCHDOG, ${MAX_MINUTES} min)"
echo
echo "── waiting for SSH ─────────────────────────────────────────"
# `ssh-url` returns a URL as soon as the contract exists, which is well before
# sshd is listening — the old loop trusted the URL and got "Connection refused".
# Poll the actual connection instead, and distinguish the two failure modes:
# refused/timeout means still booting; "Permission denied" means no SSH key is
# registered on the account, which no amount of waiting will fix.
SSH_READY=0
DENIED_STREAK=0
# vast.ai's own login banner says: "If authentication fails, try again after a
# few seconds, and double check your ssh key." Account keys take a moment to
# propagate to a freshly booted instance, so a single "Permission denied" is
# NOT proof the key is missing — treating it as fatal killed a run whose key
# was registered and had already worked on two earlier instances.
#
# So: retry, and only give up after DENIED_LIMIT consecutive refusals, which
# distinguishes "still propagating" from "genuinely no key on the account".
DENIED_LIMIT=8
# 60 x 10s = 10 min was not enough. The vllm/vllm-openai image is ~10 GB and a
# host has to pull it before sshd answers; an instance sat in "loading" for the
# whole window and the run was destroyed having done nothing. 20 minutes.
#
# WALL-CLOCK minutes, not iterations. The first version counted 120 iterations
# and assumed ~10 s each; on attempt 9 the per-iteration `vastai ssh-url` +
# probe calls stalled long enough that "20 minutes" of iterations took 88
# minutes of wall clock — $0.43 billed against a host that never booted, with
# only the watchdog left between that and worse. The deadline below is the
# actual clock, and the ssh-url call gets a hard alarm so one hung API call
# cannot eat the window.
SSH_WAIT_START=$(date +%s)
SSH_DEADLINE=$(( SSH_WAIT_START + ${SSH_WAIT_MINUTES:-20} * 60 ))
while (( $(date +%s) < SSH_DEADLINE )); do
  SSH_URL="$(perl -e 'alarm 15; exec @ARGV' -- vastai ssh-url "$INSTANCE_ID" 2>/dev/null)"
  if [[ "$SSH_URL" == ssh://* ]]; then
    HOST="$(echo "$SSH_URL" | sed -E 's|ssh://[^@]+@([^:]+):.*|\1|')"
    PORT="$(echo "$SSH_URL" | sed -E 's|.*:([0-9]+)$|\1|')"
    # Check the EXIT CODE, not the output: vast.ai's sshd prints a welcome
    # banner to stderr on every successful login, so an empty-output test never
    # fires and the loop spins against a reachable host.
    if ssh -p "$PORT" -o ConnectTimeout=6 -o BatchMode=yes \
           -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
           "root@$HOST" true >/dev/null 2>&1; then
      SSH_READY=1
      echo "  ready after $(( $(date +%s) - SSH_WAIT_START ))s: $HOST:$PORT"
      break
    fi
    PROBE="$(ssh -p "$PORT" -o ConnectTimeout=6 -o BatchMode=yes \
                 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
                 "root@$HOST" true 2>&1)"
    case "$PROBE" in
      *"Permission denied"*|*"publickey"*)
        DENIED_STREAK=$((DENIED_STREAK+1))
        echo "  key refused (${DENIED_STREAK}/${DENIED_LIMIT}) — retrying, keys can lag instance boot"
        if (( DENIED_STREAK >= DENIED_LIMIT )); then
          echo >&2
          echo "SSH refused the key ${DENIED_LIMIT} times running. Register one:" >&2
          echo "    vastai create ssh-key \"\$(cat ~/.ssh/id_ed25519.pub)\"" >&2
          echo "or paste it at https://cloud.vast.ai/manage-keys/ (SSH Keys)." >&2
          exit 1
        fi ;;
      *) DENIED_STREAK=0 ;;
    esac
  fi
  sleep 10
done
if [[ "$SSH_READY" != "1" ]]; then
  echo "instance never accepted SSH in ${SSH_WAIT_MINUTES:-20} min of wall clock" >&2
  # This is a measured failure — twenty real minutes without a bootable sshd —
  # so the machine joins the badlist like any other flunked probe. Attempt 9's
  # host escaped exactly this way and would have been redrawable.
  echo "$MACHINE" >> "$BADLIST"
  echo "  (machine $MACHINE added to the measured-failure exclusion list — never booted)"
  exit 1
fi

SSH="ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
     -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ConnectTimeout=10 root@$HOST"

echo
echo "── running the GPU gates ───────────────────────────────────"
$SSH 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv' 2>&1 | tail -3

# ---- measured throughput probe -------------------------------------------
#
# Do NOT trust the advertised `inet_up`. The host that burned the previous
# rental advertised **809 Mbit/s up** and delivered roughly **6 KB/s** — the
# figure is a self-reported benchmark, not the throughput you get from where you
# actually are. (That host was in CN; this machine is not.)
#
# So measure it: push 2 MB, time it, and bail immediately if the effective rate
# is hopeless. One minute wasted beats twenty-five.
echo "── measuring real upload throughput ────────────────────────"
PROBE="$(mktemp)"; dd if=/dev/zero of="$PROBE" bs=1m count=2 2>/dev/null
T0=$(date +%s)
scp -P "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o ConnectTimeout=10 "$PROBE" "root@$HOST:/tmp/.probe" >/dev/null 2>&1
T1=$(date +%s); rm -f "$PROBE"
ELAPSED=$(( T1 - T0 )); [[ $ELAPSED -lt 1 ]] && ELAPSED=1
KBPS=$(( 2048 / ELAPSED ))
# Derive the verdict from the ACTUAL payload and a time budget, not from a rate
# plucked out of the air. A first pass hardcoded "abort under 200 KB/s" and then
# rejected a host doing 157 KB/s — which would have moved the whole 7 MB in 45
# seconds, i.e. entirely fine. The question is never "is this fast?", it is
# "will this finish in time I am willing to pay for?".
# Sum only the files rsync will actually send, applying the SAME exclusions.
# A first version took `du -sk` of the whole repo and divided by five, which
# reported 1660 MB against a real payload of ~32 MB and produced a 25000-second
# estimate — a false abort on a perfectly usable host. Guessing at a payload is
# how a guard starts rejecting good hosts; count the bytes instead.
PAYLOAD_KB=$(find "$REPO_ROOT" -type f \
  -not -path '*/.venv/*' -not -path '*/models/*' -not -path '*/target/*' \
  -not -path '*/.git/*' -not -path '*/data/fleurs_hi/audio/*' \
  -not -path '*/bench/results/*' -not -path '*/bench/raw/*' \
  -not -path '*/demo/*' -not -path '*/logs/*' \
  -not -path '*/data/replay/synth_convo/*' \
  -print0 2>/dev/null | xargs -0 du -k 2>/dev/null | awk '{s+=$1} END{print s+0}')
# The adapter is excluded by the pattern above but re-included by the rsync
# --include rules, so add it back.
if [[ -d "$REPO_ROOT/models/adapters" ]]; then
  PAYLOAD_KB=$(( PAYLOAD_KB + $(du -sk "$REPO_ROOT/models/adapters" 2>/dev/null | cut -f1) ))
fi
(( PAYLOAD_KB < 1024 )) && PAYLOAD_KB=1024
EST=$(( PAYLOAD_KB / KBPS ))
echo "  measured   : ~${KBPS} KB/s (2 MB in ${ELAPSED}s)"
echo "  estimate   : ~${EST}s to push ~$(( PAYLOAD_KB / 1024 )) MB"
if (( EST > 240 )); then
  echo "  ABORT: ~${EST}s of upload would eat the rental. Destroying; re-run to" >&2
  echo "         draw a different host." >&2
  echo "$MACHINE" >> "$BADLIST"
  echo "  (machine $MACHINE added to the measured-failure exclusion list)"
  exit 1
fi

echo "  uploading repo ..."
# The remote directory must exist first. Base images differ: the PyTorch image
# ships a /workspace, the vllm/vllm-openai image does not, and rsync will not
# create a multi-level destination on its own. The first run against the vLLM
# image failed here and the error was then SWALLOWED by `| tail -2`, so the
# script sailed on and reported "No such file or directory" from the ssh step
# instead — a confusing symptom two stages downstream of the cause.
$SSH 'mkdir -p /workspace/voice' || { echo "cannot create remote dir" >&2; exit 1; }

# NB: no --info=stats1. macOS ships openrsync / "rsync 2.6.9 compatible" from
# 2006, which predates --info and answers with a usage dump instead of an error
# message. Stick to flags that existed in 2.6.9.
if ! rsync -az \
    -e "ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null" \
    --include 'models/' --include 'models/adapters/***' \
    --exclude '.venv' --exclude 'models/*' --exclude 'target' --exclude '.git' \
    --exclude 'data/fleurs_hi/audio' \
    --exclude 'bench/results' --exclude 'bench/raw' --exclude 'demo' \
    --exclude 'logs' --exclude 'data/replay/synth_convo' \
    "$REPO_ROOT/" "root@$HOST:/workspace/voice/"; then
  echo "UPLOAD FAILED — aborting before wasting rental time" >&2
  exit 1
fi
$SSH "test -f /workspace/voice/$REMOTE_SCRIPT" \
  || { echo "upload looked fine but $REMOTE_SCRIPT is missing remotely" >&2; exit 1; }
# The adapter is the entire point of G6 — without it vLLM serves the base model
# and the gate is "vLLM works", not "vLLM serves MY LoRA". `--exclude models`
# silently dropped it on an earlier run, so verify it landed rather than
# discovering the substitution in the results.
if [[ -d "$REPO_ROOT/models/adapters/hindi-voice-lora-peft" ]]; then
  $SSH 'test -f /workspace/voice/models/adapters/hindi-voice-lora-peft/adapter_model.safetensors' \
    && echo "  adapter    : uploaded" \
    || echo "  adapter    : MISSING — vLLM will serve the BASE model, not the LoRA"
fi
echo "  upload verified"

REMOTE_LOG="$LOGDIR/$(basename "$REMOTE_SCRIPT" .sh).log"
# Detached execution + polling, NOT a synchronous `ssh bash script`. Attempt 2
# of the Mode A campaign died at minute ~15 because the SSH connection dropped
# mid-pip and took the remote script down with it (exit 255) — the host and
# the job were both fine, the *pipe* wasn't. nohup decouples the job from the
# connection; each poll is a fresh SSH, so a transient drop costs one poll
# cycle instead of the rental. The watchdog still bounds the whole thing.
# The launch connection's exit status is NOT the launch's status. Attempt 6
# printed "launched", the flaky connection then broke, ssh exited nonzero,
# and the old `|| exit 1` destroyed an instance whose nohup'd job was almost
# certainly running fine. So: fire the launch (its ssh exit code is ignored),
# then verify by EVIDENCE — the log file the job writes — over fresh
# connections.
$SSH "cd /workspace/voice && rm -f remote.rc remote_run.log && \
      nohup bash -c 'bash $REMOTE_SCRIPT; echo \$? > remote.rc' \
        > remote_run.log 2>&1 & echo launched" || true
LAUNCHED=0
for i in 1 2 3 4 5 6; do
  sleep 5
  if $SSH 'test -s /workspace/voice/remote_run.log' 2>/dev/null; then
    LAUNCHED=1; echo "  remote job confirmed (log is growing)"; break
  fi
done
if [[ "$LAUNCHED" != "1" ]]; then
  # One clean retry: the first attempt may genuinely have died with its pipe
  # before bash ever ran.
  echo "  no evidence of the job yet — relaunching once"
  $SSH "cd /workspace/voice && rm -f remote.rc && \
        nohup bash -c 'bash $REMOTE_SCRIPT; echo \$? > remote.rc' \
          > remote_run.log 2>&1 & echo relaunched" || true
  for i in 1 2 3 4 5 6; do
    sleep 5
    if $SSH 'test -s /workspace/voice/remote_run.log' 2>/dev/null; then
      LAUNCHED=1; echo "  remote job confirmed on retry"; break
    fi
  done
fi
[[ "$LAUNCHED" == "1" ]] || { echo "could not launch remote script" >&2; exit 1; }

OFFSET=0
REMOTE_RC=""
MISSED=0
while :; do
  sleep 20
  SZ="$($SSH 'wc -c < /workspace/voice/remote_run.log' 2>/dev/null | tr -dc 0-9)"
  if [[ -n "$SZ" ]]; then
    MISSED=0
    if (( SZ > OFFSET )); then
      $SSH "tail -c +$((OFFSET+1)) /workspace/voice/remote_run.log" 2>/dev/null \
        | tee -a "$REMOTE_LOG"
      OFFSET=$SZ
    fi
    RC="$($SSH 'cat /workspace/voice/remote.rc 2>/dev/null' 2>/dev/null | tr -dc 0-9)"
    if [[ -n "$RC" ]]; then REMOTE_RC="$RC"; break; fi
  else
    MISSED=$((MISSED+1))
    echo "  (ssh poll failed, $MISSED consecutive — job continues remotely)"
    # Only give up when the host has been unreachable for ~5 minutes straight;
    # the watchdog remains the hard stop.
    if (( MISSED >= 15 )); then
      echo "  host unreachable for ~5 min — abandoning this instance" >&2
      REMOTE_RC=255
      break
    fi
  fi
done
echo "  remote script exit code: $REMOTE_RC"
# rc=3 is the remote download-speed abort; rc=255 is sustained unreachability.
# Both are measured host failures — exclude the machine from redraws.
if [[ "$REMOTE_RC" == "3" || "$REMOTE_RC" == "255" ]]; then
  echo "$MACHINE" >> "$BADLIST"
  echo "  (machine $MACHINE added to the measured-failure exclusion list)"
fi

echo "  fetching results ..."
for pair in "${FETCH_PAIRS[@]}"; do
  RSRC="${pair%%:*}"; LDST="${pair##*:}"
  mkdir -p "$REPO_ROOT/$LDST"
  rsync -az -e "ssh -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null" \
    "root@$HOST:/workspace/voice/$RSRC/" "$REPO_ROOT/$LDST/" 2>&1 | tail -1
  echo "  fetched $RSRC -> $LDST"
done

echo
echo "── done. the EXIT trap will now destroy the instance. ──────"
exit "${REMOTE_RC:-0}"
