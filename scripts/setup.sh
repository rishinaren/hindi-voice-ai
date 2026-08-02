#!/usr/bin/env bash
# Full local toolchain install, from a clean clone to a passing `make check`.
# Idempotent: safe to re-run.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"
mkdir -p logs

echo "── 1/4 rust toolchain ──────────────────────────────────────"
if ! command -v /opt/homebrew/opt/rustup/bin/cargo >/dev/null 2>&1; then
  brew install rustup
  /opt/homebrew/opt/rustup/bin/rustup default stable
else
  echo "  already installed: $(/opt/homebrew/opt/rustup/bin/rustc --version)"
fi

echo "── 2/4 system packages ─────────────────────────────────────"
for pkg in ffmpeg cmake; do
  if ! command -v "$pkg" >/dev/null 2>&1; then brew install "$pkg"; else echo "  $pkg present"; fi
done

echo "── 3/4 python venv ─────────────────────────────────────────"
if [ ! -x "$REPO_ROOT/.venv/bin/python" ]; then
  /opt/homebrew/bin/python3.11 -m venv .venv
fi
PIP="$REPO_ROOT/.venv/bin/pip"
"$PIP" install --upgrade pip wheel setuptools
"$PIP" install -r requirements.txt

echo "── 4/4 verify ──────────────────────────────────────────────"
bash scripts/check_env.sh
