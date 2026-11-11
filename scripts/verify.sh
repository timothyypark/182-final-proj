#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/icl-uv-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/icl-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/icl-matplotlib}"
mkdir -p reports/verification runs
uv run --frozen ruff check src tests
uv run --frozen ruff format --check src tests
uv run --frozen pytest -q --junitxml=reports/verification/unit.xml
# A unique pytest root preserves earlier verification runs.
verification_root=$(mktemp -d "$PWD/runs/acceptance.XXXXXX")
uv run --frozen pytest -q -s -m slow --basetemp="$verification_root" --junitxml=reports/verification/acceptance.xml
uv run --frozen python -m icl_dynamics.cli sweep --dry-run > reports/verification/sweep.txt
