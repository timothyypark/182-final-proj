# Singh-style run: end-to-end command sequence

Target: GCP g2-standard-96 VM (8x NVIDIA L4 24GB, 96 vCPU).

## 1. Setup

```bash
# 1a. Prepare base data (Omniglot archives, images.npy, splits, evaluation banks).
#     Runs `uv sync`, which installs the locked CPU-only torch; that is expected.
bash scripts/setup.sh

# 1b. Replace it with CUDA PyTorch + torchvision (cu128 for L4/Ada) and smoke-check the GPUs.
bash scripts/setup_gpu.sh
```

**From here on, never use a plain `uv run` or `uv sync`.** They re-sync the venv to the lockfile and silently
reinstall CPU-only torch. Every command below uses `uv run --no-sync`; the launcher starts jobs with the venv's
Python directly. If `torch.cuda.is_available()` ever turns False, rerun `bash scripts/setup_gpu.sh`.

## 2. Extract frozen ResNet18 features

```bash
# Single L4, ~2 min for all 1623 x 8 x 20 = 259,680 images
uv run --no-sync python -m icl_dynamics.cli extract-features --device cuda

# Creates data/omniglot/features.npy (~530 MB) and features_meta.json
```

## 3. Create Singh evaluation banks

```bash
uv run --no-sync python -m icl_dynamics.cli make-singh-banks --config configs/experiments/singh_bursty100.yaml
uv run --no-sync python -m icl_dynamics.cli make-singh-banks --config configs/experiments/singh_bursty50.yaml
```

## 4. LR sweep (seed 100)

6 LRs x 3 optimizers x 2 burstiness = 36 jobs, spread across 8 GPUs.

```bash
uv run --no-sync python -m icl_dynamics.cli singh-launch sweep --jobs-per-gpu 6
# Or via the shell wrapper:
# bash scripts/launch_singh.sh sweep --jobs-per-gpu 6
```

The launcher auto-detects GPU count and assigns jobs round-robin. On rerun it
inspects each run directory and decides the action:

- **complete** -- skip (already done)
- **diverged** -- skip (status.json marker present; will not retry)
- **partial** -- resume from latest checkpoint
- **absent** -- start fresh

Use `--dry-run` to preview all decisions without running anything (works on
macOS without GPUs).

```bash
uv run --no-sync python -m icl_dynamics.cli singh-launch sweep --dry-run
```

## 5. Select best LRs

After all sweep runs complete:

```bash
uv run --no-sync python -m icl_dynamics.cli singh-select --runs-dir runs --output runs/singh_selection.json
```

This scans both `singh_bursty100` and `singh_bursty50` sweep directories,
reports diverged and incomplete runs, and writes a unified `selection.json`
keyed by `(optimizer, p_bursty)` with edge-of-grid flags and the full per-LR
table. Diverged runs are excluded from selection (distinct from incomplete).

## 6. Final runs (seeds 0, 1, 2)

3 seeds x 3 optimizers x 2 burstiness = 18 jobs.

```bash
uv run --no-sync python -m icl_dynamics.cli singh-launch final \
    --selection-json runs/singh_selection.json --jobs-per-gpu 6
```

The launcher validates all 6 `(optimizer, burstiness)` pairs before starting.
It exits non-zero if any pair is missing or has no valid LR.

## 7. Plot results

```bash
uv run --no-sync python -m icl_dynamics.cli singh-plot --runs-dir runs --output reports/singh --log-x
# Produces one panel per (optimizer x burstiness) with ICL/IWL/CIWL curves
# CSV export: reports/singh/singh_curves.csv
```

## Notes

- Each training job uses 1 CPU thread (`threads: 1` in config) to avoid oversubscription.
- The launcher sets `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` per job.
- For MPS (optional, may improve GPU utilization with many small jobs per GPU):
  ```bash
  for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i nvidia-cuda-mps-control -d; done
  ```
- **Divergence**: if training produces non-finite loss, the runner writes
  `status.json {"status": "diverged", ...}` to the run directory and exits
  with code 2. The launcher and `singh-select` treat these as permanently
  failed (not retried, excluded from LR selection).
- Resume-on-rerun: completed and diverged runs are skipped; partial runs resume
  from their latest checkpoint.
- `--dry-run` prints each job's decided action and GPU assignment without
  running anything.
