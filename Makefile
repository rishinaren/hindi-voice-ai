# Conversational Hindi Voice AI — reproducible entry points.
#
# Everything below assumes `source env.sh` semantics; the Makefile applies them
# itself so `make <target>` works from a clean shell.

SHELL := /bin/bash
REPO_ROOT := $(shell pwd)
VENV := $(REPO_ROOT)/.venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
CARGO_BIN := /opt/homebrew/opt/rustup/bin
export PATH := $(CARGO_BIN):$(PATH)
export HF_HOME := $(REPO_ROOT)/models/hf
ORCH := $(REPO_ROOT)/rust/orchestrator

.DEFAULT_GOAL := help
.PHONY: help check setup space test bench demo offline-test clean clean-models fmt \
        models build bargein lora-eval corpus

help: ## Show this help
	@echo "Conversational Hindi Voice AI"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'
	@echo ""

check: ## P0 exit gate: verify the toolchain and report the environment
	@bash scripts/check_env.sh

space: ## Report disk headroom and what this repo is consuming
	@echo "── volume ─────────────────────────────────────────────"
	@df -h /System/Volumes/Data | tail -1
	@echo "── repo ───────────────────────────────────────────────"
	@du -sh $(REPO_ROOT) 2>/dev/null || true
	@for d in models .venv rust/orchestrator/target data bench; do \
		if [ -e "$(REPO_ROOT)/$$d" ]; then \
			printf "  %-28s %s\n" "$$d" "$$(du -sh "$(REPO_ROOT)/$$d" 2>/dev/null | cut -f1)"; \
		fi; \
	done

setup: ## Install the full local toolchain (python venv + rust + deps)
	@bash scripts/setup.sh

models: ## Download all models (~1.9 GB) + the Hindi speech eval set. No credentials needed.
	@$(PY) scripts/fetch_models.py

build: ## Build the Rust orchestrator (release)
	@cd $(ORCH) && cargo build --release

corpus: ## Build the fixed replay corpus (needs the TTS service running)
	@$(PY) scripts/build_replay_corpus.py

bargein: ## G4: barge-in trials, verified server-side
	@bash scripts/bargein_test.sh --trials 30

lora-eval: ## G2: base vs LoRA on the held-out Hindi eval
	@$(PY) python/lora/eval_adapter.py

test: ## Run all tests: rust unit tests + python numerics tests
	@echo "── cargo test ─────────────────────────────────────────"
	@if [ -f $(ORCH)/Cargo.toml ]; then cd $(ORCH) && cargo test; \
	 else echo "  (orchestrator not built yet — P2)"; fi
	@echo "── pytest ─────────────────────────────────────────────"
	@if [ -d kernels/tests ] && compgen -G "kernels/tests/test_*.py" >/dev/null; then \
		$(PY) -m pytest kernels/tests -q; \
	 else echo "  (kernel tests not written yet — P6)"; fi

bench: ## Run the full measurement harness and regenerate every table
	@bash scripts/run_bench.sh

demo: ## Live mic->speaker Hindi conversation (Mode A if available, else Mode B)
	@bash scripts/demo.sh

offline-test: ## G9: full conversation with network down and no GPU, with egress proof
	@bash scripts/offline_test.sh

fmt: ## Format rust + python
	@cd $(ORCH) 2>/dev/null && cargo fmt || true

clean: ## Remove build artifacts (keeps models and bench results)
	@cd $(ORCH) 2>/dev/null && cargo clean || true
	@find . -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache
	@echo "cleaned build artifacts"

clean-models: ## Reclaim disk: delete downloaded weights (bench results survive)
	@echo "This deletes $(shell du -sh models 2>/dev/null | cut -f1) of weights."
	@rm -rf models/hf models/gguf models/onnx models/mlx
	@echo "models/ cleared. bench/raw/ measurements are untouched."
