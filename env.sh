# Source this to get a consistent toolchain PATH for this repo.
#   source env.sh
#
# Homebrew's `rustup` formula puts the cargo/rustc shims in
# /opt/homebrew/opt/rustup/bin, NOT in ~/.cargo/bin (which is where the
# upstream rustup-init installer puts them). Anything that shells out to
# cargo must have this on PATH.

_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")" && pwd)"

export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
export REPO_ROOT="$_REPO_ROOT"
export VENV="$_REPO_ROOT/.venv"
export PY="$VENV/bin/python"
export PIP="$VENV/bin/pip"

# Keep every model download inside the repo so disk accounting is honest and
# `make clean-models` actually reclaims the space. This machine has very
# little headroom (see docs/HARDWARE.md).
export HF_HOME="$_REPO_ROOT/models/hf"
export HF_HUB_ENABLE_HF_TRANSFER=0

# Deterministic, single-process CPU math for benchmarking. Overridden
# explicitly by the benchmark scripts that want to measure multi-thread.
export TOKENIZERS_PARALLELISM=false

unset _REPO_ROOT
