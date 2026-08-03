#!/usr/bin/env bash
# EMERGENCY STOP: destroy every Vast.ai instance on this account.
#
# `provision.sh` destroys its instance on every *catchable* exit — success,
# failure, Ctrl-C, SIGTERM, or its own watchdog. It cannot catch SIGKILL. If the
# controlling process is SIGKILLed (OOM killer, `kill -9`, a harness reaping a
# background task), the trap never runs and the instance keeps billing.
#
# The orphaned watchdog subshell is a partial backstop — it survives the parent
# and still issues a destroy when its timer expires — but it dies with the shell
# session. So this exists as the manual last resort.
#
# Run it any time you are unsure. It is idempotent and safe: with no instances
# running it prints "nothing to destroy" and exits 0.
#
#   scripts/gpu/destroy_all.sh          # list, ask, destroy
#   scripts/gpu/destroy_all.sh --force  # no prompt

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
REPO_ROOT="$(pwd)"
export PATH="$REPO_ROOT/.venv/bin:$PATH"

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

helper() {
  "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/scripts/gpu/_vast_helpers.py" "$@"
}

RAW="$(vastai show instances --raw 2>/dev/null)"
IDS="$(printf '%s' "$RAW" | "$REPO_ROOT/.venv/bin/python" -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(0)
if isinstance(d, list):
    for i in d:
        if i.get("id"):
            print(i["id"], i.get("actual_status", "?"), i.get("dph_total", 0))
')"

if [[ -z "$IDS" ]]; then
  echo "nothing to destroy — no instances on this account."
  vastai show user --raw 2>/dev/null | helper balance
  exit 0
fi

echo "── RUNNING INSTANCES (these are billing) ───────────────────"
printf '%s\n' "$IDS" | while read -r id status dph; do
  printf "  id=%-12s status=%-12s \$%s/hr\n" "$id" "$status" "$dph"
done
echo

if [[ "$FORCE" != "1" ]]; then
  read -r -p "Destroy ALL of the above? [y/N] " ans
  [[ "$ans" == "y" || "$ans" == "Y" ]] || { echo "aborted — instances still running."; exit 1; }
fi

printf '%s\n' "$IDS" | while read -r id _ _; do
  echo "destroying $id ..."
  vastai destroy instance -y "$id" 2>&1 | tail -1
done

sleep 5
LEFT="$(vastai show instances --raw 2>/dev/null | "$REPO_ROOT/.venv/bin/python" -c '
import json,sys
try: d=json.load(sys.stdin)
except Exception: d=[]
print(len(d) if isinstance(d,list) else 0)')"
echo
if [[ "$LEFT" == "0" ]]; then
  echo "confirmed: 0 instances remaining."
else
  echo "WARNING: $LEFT instance(s) still listed. Re-run, or destroy manually at"
  echo "         https://cloud.vast.ai/instances/"
fi
vastai show user --raw 2>/dev/null | helper balance
