#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Install CUDA-compatible PyTorch 2.9.1 + torchvision 0.24.1 on a multi-GPU machine.
# Tested on GCP g2-standard-96 (8x NVIDIA L4 24GB, Ada/sm_89).
# Also works on A100 (sm_80) and other Ampere/Ada/Hopper GPUs.
#
# Prerequisites: CUDA toolkit 12.x, Python 3.11-3.13, uv.
#
# Usage:
#   bash scripts/setup_gpu.sh
#
# This does NOT modify uv.lock. It installs CUDA wheels into the existing venv.
# Run scripts/setup.sh FIRST (it runs `uv sync`, which installs the locked CPU build).
# Afterwards, every command must use `uv run --no-sync` (or export UV_NO_SYNC=1);
# a plain `uv run` re-syncs to the lockfile and silently reinstalls CPU-only torch.

echo "=== Setting up CUDA PyTorch for GPU training ==="

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/icl-uv-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/icl-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/icl-matplotlib}"
uv sync --frozen

echo "Installing CUDA PyTorch 2.9.1 and torchvision 0.24.1 (cu128)..."
uv pip install \
    torch==2.9.1+cu128 \
    torchvision==0.24.1+cu128 \
    --index-url https://download.pytorch.org/whl/cu128 \
    --reinstall

echo ""
echo "=== CUDA smoke check ==="
uv run --no-sync python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
n_gpus = torch.cuda.device_count()
print(f'GPU count: {n_gpus}')
if not torch.cuda.is_available() or n_gpus == 0:
    print('WARNING: CUDA not available. Check driver and toolkit installation.')
    exit(1)
for i in range(n_gpus):
    name = torch.cuda.get_device_name(i)
    mem = torch.cuda.get_device_properties(i).total_memory / 1e9
    print(f'  GPU {i}: {name} ({mem:.1f} GB)')
print(f'CUDA version: {torch.version.cuda}')
x = torch.randn(2, 2, device='cuda')
y = x @ x.T
print(f'GPU matmul OK: {y.shape}')

import torchvision
print(f'torchvision version: {torchvision.__version__}')
print('=== GPU setup complete ===')
"
