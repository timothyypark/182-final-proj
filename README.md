# Omniglot ICL versus IWL

A PyTorch research implementation for comparing AdamW, momentum SGD, and Muon on Transformer attention/MLP matrices while training a shared AdamW-controlled visual encoder, embeddings, normalization parameters, and output head. The model uses original 105×105 Omniglot images, a jointly trained small ResNet, and a 17-token causal Transformer.

## Learning-rate study (ICL vs IWL): results, weights and docs

**New to the project? Start with `docs/OVERVIEW.md`.** It covers the question, findings, history, and which docs are current.

This study asks why learning rate changes in-context learning (ICL) versus in-weights learning (IWL). It uses the Singh-style setup: frozen ResNet18 features, a 2-layer attention-only transformer, and 2 context pairs.

- **Model weights:** https://huggingface.co/Bnobvey/icl-lr-race-omniglot
  - The full attention-LR × control-LR grid: 32 models, 40 checkpoints each (step 0 to 625k).
  - Weights-only safetensors, plus each run's config and eval log.
  - The model card shows how to load a checkpoint.
- **Results write-up:** `docs/drawer-results.md`
  - Experiment 1: attention-LR sweep.
  - Experiment 2: attention LR × control LR grid.
- **Race model:** `docs/race-model.md`, a minimal model fitted to the grid.
- **Metrics and figures:** `results/drawer50/` (`figs/` 1-9).
- **Configs:**
  - `configs/experiments/drawer_bursty50.yaml`
  - `configs/drawer50_adamw_jobs.json` (Experiment 1)
  - `configs/drawer50_lr2d_jobs.json` (Experiment 2)
- **Scripts:**
  - `scripts/plot_drawer50.py`, `scripts/plot_lr2d.py`: figures.
  - `scripts/eval_step0.py`, `scripts/eval_checkpoints.py`: checkpoint evals.
  - `scripts/race_model.py`: the race model.
  - `scripts/export_weights.py`: the Hugging Face export.
- **How to run:** `docs/singh-runbook.md`. Use `--config configs/experiments/drawer_bursty50.yaml` when preparing data and building banks, and the job lists above with `singh-launch jobs`.
- **Earlier optimizer study:** `docs/singh-results.md`.

## Reproducing the results

See **[REPRODUCE.md](REPRODUCE.md)** for the full reproduction guide: setup, data preparation, training commands for every experiment, circuit analysis, and a table mapping each paper figure and table to its generating script.

## Install and prepare

Requires Python 3.11–3.13 and `uv`. Run commands from the repository root:

```bash
bash scripts/setup.sh
export UV_CACHE_DIR=/tmp/icl-uv-cache
export MPLCONFIGDIR=/tmp/icl-matplotlib
export XDG_CACHE_HOME=/tmp/icl-cache
uv run --frozen pytest -q
```

Setup installs the locked dependencies, checksum-validates both original Omniglot archives, builds a lossless uint8 image array, and generates deterministic split manifests and immutable evaluation banks. It can be rerun without replacing existing compatible data. The CPU build of PyTorch 2.9.1 includes native `torch.optim.Muon`. There are no services, API keys, or accounts to configure. Network destinations are PyPI, Python package files, the PyTorch CPU index, and `raw.githubusercontent.com`.

The CPU dependency index is intentional for this environment. For GPU training, run `bash scripts/setup_gpu.sh` after setup.sh to install CUDA PyTorch. **After that, always use `uv run --no-sync` (or `export UV_NO_SYNC=1`); a plain `uv run` re-syncs to the lockfile and silently reinstalls CPU-only torch.** CPU FP32 and BF16 are supported. The package uses relative data/run paths, so invoke the CLI from the repository root.

## Configuration and scientific scope

- `configs/experiments/bursty50.yaml` and `bursty100.yaml`: primary 1,055/162/406 class split, fixed labels 0–1054, uniform class sampling, 3 layers, 64 dimensions, 8 heads, 256-wide MLP.
- `configs/models/`: configurable 3-, 6-, and 12-layer architectures.
- `configs/experiments/bursty50_aug8.yaml` and `bursty100_aug8.yaml`: same base split as above with 8x class augmentation (4 rotations x 2 flip states), yielding 8,440 training / 1,296 validation / 3,248 test virtual classes. Each episode enforces distinct base characters across class slots.
- `configs/experiments/paper1600.yaml`: separate 1,600/0/23 split with a 1,600-label head. This is a split compatibility configuration, **not a claim of exact paper replication**. There is no unseen-class validation set; automated held-out ICL tuning rejects this configuration. Establish a separate validation protocol before a replication study. Its validation banks contain only familiar-class metrics; test classes remain unused in training.
- `configs/experiments/verification.yaml`: full image resolution and model, batch 2, 1,000 updates, and 16 evaluation episodes per metric. This is a plumbing check, not an experiment result.

Configuration inheritance uses `extends` paths relative to the containing YAML file. Every run records the fully resolved configuration. Model and sampling details and deliberate reference differences are in [docs/methodology.md](docs/methodology.md).

## Verify without launching the study

```bash
bash scripts/verify.sh
```

The ordinary test suite checks real data integrity, samplers, causal attention at all three depths, optimizer membership/updates, shared initializations, known-answer metrics, tiny-dataset overfitting, BF16 execution, and exact interrupted/resumed training. The separately marked `slow` acceptance suite runs the actual model for **1,000 steps per optimizer**, including periodic validation/checkpointing, independent checkpoint evaluation, and plotting. Full pilots and the 18-run study are separate commands below and are not part of setup. Verification artifacts go into `reports/verification` and `runs/acceptance*`.

## Training and resume (for later)

```bash
uv run --frozen python -m icl_dynamics.cli train \
  --config configs/experiments/bursty100.yaml --optimizer adamw --seed 0 --max-steps 10000

uv run --frozen python -m icl_dynamics.cli resume \
  --run-dir runs/<condition>/<architecture>/<optimizer>/seed_0/<config-hash> \
  --checkpoint latest --max-steps 100000
```

`--optimizer`, `--seed`, `--lr`, `--batch-size`, `--device`, `--precision`, and `--max-steps` override training settings. Gradient accumulation is configured in YAML; the effective batch size is `batch_size * accumulation_steps`. Seeds control initialization and training episodes separately from split and evaluation seeds. Every paired optimizer uses the same initialization and episode indices.

A run directory is identified by dataset/configuration, condition, architecture, optimizer, and seed. Changing only `max_steps` extends an existing run through `resume`; other changes create distinct hashes. Existing runs cannot be silently overwritten, and concurrent writers are rejected. Checkpoints at update zero, requested early points, periodic intervals, and the final update are atomic snapshots; training continues after saving. Checkpoints contain full RNG, optimizer, scheduler, scaler, manifest, and provenance state. Resume after an earlier checkpoint archives later snapshots and trims later metric rows. Only load trusted checkpoints: PyTorch must deserialize Python/NumPy RNG state.

## Validation, final testing, and plots

```bash
uv run --frozen python -m icl_dynamics.cli eval \
  --run-dir runs/<run-directory> --split val --checkpoint step_010000
uv run --frozen python -m icl_dynamics.cli plot --runs-dir runs --output reports/phase1
```

Evaluation reports held-out/familiar ICL, IWL, context override, and matched no-context controls. Two-way tasks report restricted accuracy, full-vocabulary top-1, and candidate probability mass. Override also reports memorized-label accuracy. Plotting exports CSV, PNG, and SVG and separates different dataset splits. Independent evaluation loads checkpoint settings and verifies the exact bank and split hashes; it runs FP32 on CPU for portability.

Test evaluation requires `--split test --allow-test`. Use it only after optimizer learning rates, architecture, and checkpoint choices are frozen. Setup creates test-bank indices for reproducibility but does not evaluate the test split.

## Equal-budget tuning and launch plans

```bash
uv run --frozen python -m icl_dynamics.cli tune --dry-run
uv run --frozen python -m icl_dynamics.cli sweep --dry-run
bash scripts/launch_phase1.sh --dry-run
```

`tune` offers separate `--adamw-lrs`, `--sgd-lrs`, and `--muon-lrs` lists with equal trial counts and update budgets. Trials share control-optimizer hyperparameters, seed and data; terminal held-out validation ICL accuracy is saved in `tuning_scores.json`. Freeze a selection rule before running trials and use independent paired seeds for the main study. The supplied learning rates are starting values, not tuned results. Omitting `--dry-run` executes sequential jobs. `--resume` continues the latest completed checkpoint in each matching run.

The main matrix is two burstiness conditions × three optimizers × three seeds = 18 runs. Establish the AdamW pilot and architecture first. The 100k horizon, learning rates, GPU choice, and any longer transience study remain future experimental decisions. No inference about ICL emergence or optimizer superiority follows from setup checks.
