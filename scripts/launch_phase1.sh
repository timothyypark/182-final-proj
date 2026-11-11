#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Run only after the pilot, equal-budget tuning and architecture decisions are frozen.
uv run --frozen python -m icl_dynamics.cli sweep --experiments bursty50,bursty100 --optimizers adamw,sgd_momentum,muon --seeds 0,1,2 "$@"
