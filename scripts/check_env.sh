#!/usr/bin/env bash
# P0 exit gate. Verifies the toolchain, reports the environment, and fails
# loudly if anything the build depends on is missing.
#
# This never prints a credential value — only whether the variable is set.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"
PY="$REPO_ROOT/.venv/bin/python"
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

FAIL=0
WARN=0

bold() { printf "\033[1m%s\033[0m\n" "$1"; }
ok()   { printf "  \033[32mOK\033[0m    %s\n" "$1"; }
bad()  { printf "  \033[31mFAIL\033[0m  %s\n" "$1"; FAIL=$((FAIL+1)); }
warn() { printf "  \033[33mWARN\033[0m  %s\n" "$1"; WARN=$((WARN+1)); }
info() { printf "  ----  %s\n" "$1"; }

bold "── toolchain ───────────────────────────────────────────────"

if [ -x "$PY" ]; then
  ok "python $("$PY" -c 'import sys;print(".".join(map(str,sys.version_info[:3])))') at .venv"
else
  bad "no venv at .venv — run: make setup"
fi

if command -v cargo >/dev/null 2>&1; then
  ok "cargo $(cargo --version | awk '{print $2}') / rustc $(rustc --version | awk '{print $2}')"
else
  bad "cargo not on PATH (expected /opt/homebrew/opt/rustup/bin — see DECISIONS.md D-005)"
fi

command -v ffmpeg >/dev/null 2>&1 && ok "ffmpeg $(ffmpeg -version 2>/dev/null | head -1 | awk '{print $3}')" \
                                  || warn "ffmpeg missing (needed for audio conversion)"
command -v cmake  >/dev/null 2>&1 && ok "cmake $(cmake --version | head -1 | awk '{print $3}')" \
                                  || warn "cmake missing (needed to build llama.cpp)"

bold "── python packages ─────────────────────────────────────────"
if [ -x "$PY" ]; then
  "$PY" - <<'PYEOF'
import importlib
REQUIRED = ["numpy","scipy","soundfile","librosa","torch","torchaudio",
            "transformers","peft","datasets","mlx_lm","onnxruntime","huggingface_hub"]
missing = []
for m in REQUIRED:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", "?")
        print(f"  \033[32mOK\033[0m    {m} {v}")
    except Exception as e:
        print(f"  \033[31mFAIL\033[0m  {m}: {type(e).__name__}")
        missing.append(m)
raise SystemExit(1 if missing else 0)
PYEOF
  [ $? -ne 0 ] && FAIL=$((FAIL+1))
fi

bold "── compute ─────────────────────────────────────────────────"
info "CPU: $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.logicalcpu) logical cores"
info "RAM: $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB"

if command -v nvidia-smi >/dev/null 2>&1; then
  ok "NVIDIA GPU present: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
  info "No NVIDIA GPU (expected on Apple silicon). Mode A is remote-only — see BLOCKED.md"
fi

if [ -x "$PY" ]; then
  "$PY" -c "import mlx.core as mx; a=mx.ones((4,4)); mx.eval(a); print('  \033[32mOK\033[0m    MLX Metal backend live (device: %s)' % mx.default_device())" 2>/dev/null \
    || warn "MLX Metal backend did not initialise — LoRA training (P4) depends on it"
fi

bold "── credentials (presence only, values never read) ──────────"
for v in VAST_API_KEY RUNPOD_API_KEY HF_TOKEN; do
  if [ -n "${!v:-}" ]; then ok "$v is set"; else info "$v unset"; fi
done
if [ -z "${VAST_API_KEY:-}" ] && [ -z "${RUNPOD_API_KEY:-}" ]; then
  warn "No cloud-GPU credential. Gates G3/G6/G8 stay blocked. See BLOCKED.md BLOCK-1."
fi

bold "── disk (a live constraint on this build) ──────────────────"
AVAIL_KB=$(df -k /System/Volumes/Data | tail -1 | awk '{print $4}')
AVAIL_GB=$(echo "scale=1; $AVAIL_KB/1048576" | bc)
info "free on volume: ${AVAIL_GB} GiB"
if   (( AVAIL_KB < 2097152 )); then bad  "under 2 GiB free — downloads will fail. Run: make clean-models"
elif (( AVAIL_KB < 5242880 )); then warn "under 5 GiB free — bake-off must stay delete-after-measure (DECISIONS.md D-006)"
else ok "headroom acceptable"; fi

bold "── audio devices ───────────────────────────────────────────"
system_profiler SPAudioDataType 2>/dev/null \
  | awk '/Devices:/{f=1;next} f&&/^        [A-Za-z]/{gsub(/:$/,"");gsub(/^ +/,"");print "  ----  "$0}' \
  | head -8

echo
if   (( FAIL > 0 )); then bold "make check: FAILED ($FAIL failures, $WARN warnings)"; exit 1
elif (( WARN > 0 )); then bold "make check: PASSED with $WARN warning(s)"; exit 0
else bold "make check: PASSED"; exit 0; fi
