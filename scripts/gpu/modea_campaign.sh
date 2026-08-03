#!/usr/bin/env bash
# The Mode A campaign: one rental that measures G6/G3/G5/G7 on a 4090.
#
# Everything hard-won from the first nine rentals is inherited from
# provision.sh (destroy-before-create, watchdog, measured upload probe,
# adapter-landed verification). What this wrapper changes:
#
#   * image: pytorch runtime (~3.4 GB) instead of vllm/vllm-openai (~10 GB).
#     The 10 GB pull is what killed the last campaign — an instance sat in
#     "loading" past the 20-minute SSH window. A smaller, commonly-cached
#     image converts an unbounded pre-SSH risk into a measurable post-SSH
#     step (pip install vllm), which modea_remote.sh probes and can abort.
#   * remote script: scripts/gpu/modea_remote.sh (5 ablation rows + G6 trace
#     + G7 behaviour cells), not the G8 kernel gates.
#   * brings home bench/results/modea, logs, and demo/conversation_gpu.wav.
#
# Usage:  scripts/gpu/modea_campaign.sh [--dry-run]

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export GPU_IMAGE="${GPU_IMAGE:-pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime}"

exec scripts/gpu/provision.sh \
  --max-minutes "${MAX_MINUTES:-75}" \
  --max-price "${MAX_PRICE:-0.45}" \
  --script scripts/gpu/modea_remote.sh \
  --fetch bench/results/modea:bench/results/modea \
  --fetch logs:logs/gpu/modea_remote \
  --fetch demo:demo/modea \
  "$@"
