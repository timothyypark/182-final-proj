#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/icl-uv-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/icl-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/icl-matplotlib}"
uv sync --frozen
for config in bursty50 bursty50_aug8 paper1600; do
  uv run --frozen python -m icl_dynamics.cli prepare-data --config "configs/experiments/${config}.yaml"
  uv run --frozen python -m icl_dynamics.cli make-eval-banks --config "configs/experiments/${config}.yaml"
done
uv run --frozen python -m icl_dynamics.cli make-eval-banks --config configs/experiments/verification.yaml

# Drawer split (main LR-study experiment)
uv run --frozen python -m icl_dynamics.cli prepare-data --config configs/experiments/drawer_bursty50.yaml
uv run --frozen python -m icl_dynamics.cli make-eval-banks --config configs/experiments/drawer_bursty50.yaml

# Singh-style eval banks (optimizer study; uses the same split as bursty50_aug8)
uv run --frozen python -m icl_dynamics.cli make-singh-banks --config configs/experiments/singh_bursty100.yaml
