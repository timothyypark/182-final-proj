#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Thin wrapper around the Python launcher. See:
#   uv run --frozen python -m icl_dynamics.cli singh-launch --help
#
# Usage:
#   bash scripts/launch_singh.sh sweep [--dry-run] [--gpus N] [--jobs-per-gpu K]
#   bash scripts/launch_singh.sh final --selection-json runs/singh_selection.json [--dry-run]
#
# Workflow:
#   1. bash scripts/launch_singh.sh sweep
#   2. uv run --frozen python -m icl_dynamics.cli singh-select --runs-dir runs
#   3. bash scripts/launch_singh.sh final --selection-json runs/singh_selection.json
#
# Optional: enable NVIDIA MPS per GPU for better kernel scheduling:
#   for i in $(seq 0 $((N_GPUS-1))); do
#     CUDA_VISIBLE_DEVICES=$i nvidia-cuda-mps-control -d
#   done

exec uv run --frozen python -m icl_dynamics.cli singh-launch "$@"
