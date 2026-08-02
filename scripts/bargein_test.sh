#!/usr/bin/env bash
# G4 — barge-in: prove the assistant stops when interrupted, and that the LLM
# generation is genuinely CANCELLED rather than muted.
#
# The distinction is the whole gate. Muting the speaker is trivial and worthless:
# the server keeps decoding, the KV slot stays busy, and the next turn queues
# behind work nobody will hear. So this test checks the server side, not the
# client's word for it:
#
#   * llama.cpp's /metrics endpoint exposes the number of tokens it has decoded.
#     A cancelled request stops advancing that counter within a few hundred ms.
#     A muted one keeps climbing to max_tokens.
#   * llama.cpp's /slots endpoint reports whether a slot is still processing.
#     After a real cancellation the slot returns to idle.
#
# Usage:  scripts/bargein_test.sh [--trials 30]

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

TRIALS="${TRIALS:-30}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --trials) TRIALS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

OUT="$REPO_ROOT/bench/results/bargein"
mkdir -p "$OUT"
exec "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/python/bench/bargein_probe.py" \
  --trials "$TRIALS" --out "$OUT/bargein.json"
