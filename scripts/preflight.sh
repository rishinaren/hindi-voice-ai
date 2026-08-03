#!/usr/bin/env bash
# Is this machine quiet enough to trust a latency measurement?
#
# Run this BEFORE scripts/run_bench.sh. The whole reason the ablation table in
# RESULTS.md is empty is that this check did not exist when it was needed: the
# host was running another project's job at a load average of 14.38 on 8 cores
# with 11.1 GB of swap in use, and per-turn latency drifted 4.7x *within a
# single run*. A table built on that measures run order, not configuration.
#
# Exits 0 if the machine is fit to benchmark, 1 if not.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

FAIL=0
ok()   { printf "  \033[32mOK\033[0m    %s\n" "$1"; }
bad()  { printf "  \033[31mBAD\033[0m   %s\n" "$1"; FAIL=1; }
warn() { printf "  \033[33mWARN\033[0m  %s\n" "$1"; }

CORES=$(sysctl -n hw.logicalcpu)
echo "── benchmark preflight ─────────────────────────────────────"

# --- 1. load average ------------------------------------------------------
LOAD1=$(sysctl -n vm.loadavg | awk '{print $2}')
LOAD5=$(sysctl -n vm.loadavg | awk '{print $3}')
THRESH=$(echo "$CORES * 0.4" | bc -l)
if (( $(echo "$LOAD1 < $THRESH" | bc -l) )); then
  ok "load average ${LOAD1} (1 min) on ${CORES} cores"
else
  bad "load average ${LOAD1} (1 min), ${LOAD5} (5 min) on ${CORES} cores — too busy"
fi

# --- 2. memory / swap -----------------------------------------------------
FREE_PCT=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/{gsub(/%/,"");print $2}')
# `vm.swapusage` prints: total = 12288.00M  used = 11074.44M  free = 1162.81M
# so the *used* figure is field 6, not 7. Field 7 is the literal word "free",
# which silently made this check always pass.
SWAP_USED=$(sysctl -n vm.swapusage | awk '{gsub(/M/,"",$6); print $6}')
if [[ -n "$FREE_PCT" ]] && (( FREE_PCT >= 25 )); then
  ok "memory ${FREE_PCT}% free"
else
  bad "memory only ${FREE_PCT:-?}% free — MLX/ORT will swap and every timing is noise"
fi
if (( $(echo "${SWAP_USED:-0} < 4000" | bc -l) )); then
  ok "swap ${SWAP_USED:-0} MB in use"
else
  warn "swap ${SWAP_USED} MB in use — the machine has been under pressure recently"
fi

# --- 3. other heavy processes --------------------------------------------
echo "── top CPU consumers ───────────────────────────────────────"
BUSY=$(ps -Ao pcpu,comm -r | awk 'NR>1 && $1>20 {printf "    %5.1f%%  %s\n", $1, $2}' | head -6)
if [[ -z "$BUSY" ]]; then
  ok "nothing above 20% CPU"
else
  echo "$BUSY"
  bad "other processes are competing for CPU — stop them or benchmark elsewhere"
fi

# --- 4. thermal state -----------------------------------------------------
# A fanless MacBook Air throttles hard under sustained load. There is no public
# per-core thermal counter, so use a proxy: run a short fixed workload twice and
# compare. If the second pass is much slower, the machine is already hot.
echo "── thermal proxy ───────────────────────────────────────────"
T1=$( { /usr/bin/time -p python3 -c "
import hashlib
for _ in range(400000): hashlib.sha256(b'x'*256).digest()
" ; } 2>&1 | awk '/real/{print $2}')
T2=$( { /usr/bin/time -p python3 -c "
import hashlib
for _ in range(400000): hashlib.sha256(b'x'*256).digest()
" ; } 2>&1 | awk '/real/{print $2}')
RATIO=$(echo "$T2 / $T1" | bc -l 2>/dev/null || echo 1)
printf "  pass 1 %.2fs, pass 2 %.2fs (ratio %.2f)\n" "$T1" "$T2" "$RATIO"
if (( $(echo "$RATIO < 1.15" | bc -l) )); then
  ok "no obvious throttling"
else
  bad "second pass ${RATIO}x slower — machine is already throttling; let it cool"
fi

# --- 5. power -------------------------------------------------------------
if pmset -g ps 2>/dev/null | grep -q "AC Power"; then
  ok "on AC power"
else
  warn "on battery — macOS throttles aggressively; plug in before benchmarking"
fi

echo
if (( FAIL )); then
  echo "── VERDICT: do NOT benchmark now ───────────────────────────"
  echo "  Numbers taken in this state are not defensible. Fix the items"
  echo "  marked BAD, or run the benchmark on the rented GPU box instead"
  echo "  (scripts/gpu/provision.sh), which is neither shared nor fanless."
  exit 1
fi
echo "── VERDICT: fit to benchmark ───────────────────────────────"
echo "  scripts/run_bench.sh --turns 50"
exit 0
