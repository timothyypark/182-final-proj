# Reproducing the results

This document covers setup, training, analysis, and figure generation for every
result in the paper and in the repository.

## Story

1. We set out to compare optimizers (AdamW, SGD+momentum, Muon) on ICL vs IWL
   with Omniglot. Optimizer choice barely mattered; the learning rate mattered a
   lot. Two implementations of that study exist and both stay:
   - `gpu_sweep/` -- Maitree's standalone pipeline (`train.py`, run logs, final
     checkpoints, figures, 1M-step runs). See `gpu_sweep/README.md` and
     `gpu_sweep/RESULTS.md`.
   - The main `icl_dynamics` package pipeline, whose results are in
     `results/singh_aug8/` (2-layer, paper Figure `fig_optim` and Table
     `tab:optim`) and `results/singh4l/` (4-layer). Docs:
     `docs/singh-results.md`.

2. We studied the learning rate directly with AdamW: an attention-LR sweep
   (Experiment 1), then a 2D grid of attention LR x control LR (Experiment 2),
   circuit analysis on grid checkpoints, and freeze interventions. Results:
   `results/drawer50/`, `results/drawer50/circuit/`,
   `results/drawer50/freeze_runs/`, `results/drawer50/circuit_freeze/`. Docs:
   `docs/drawer-results.md`, `docs/circuit-analysis.md`, `docs/race-model.md`.

3. Follow-up runs in progress: `configs/drawer50_seeds_freeze_jobs.json` (extra
   seeds on boundary grid cells + freeze-timing sweep). Results pending.

## Setup

### CPU (local development, plotting, dry-runs)

Requires Python 3.11-3.13 and [uv](https://docs.astral.sh/uv/).

```bash
bash scripts/setup.sh
```

This installs locked dependencies (CPU-only PyTorch 2.9.1), downloads and
validates the Omniglot archives, builds `data/omniglot/images.npy` (a lossless
uint8 array of all 1,623 x 20 images at 105x105), and generates deterministic
split manifests and immutable evaluation banks under `data/omniglot/`.

### GPU (training)

On a CUDA machine, run setup.sh first, then:

```bash
bash scripts/setup_gpu.sh
```

This replaces CPU PyTorch with the CUDA 12.8 build (tested on L4, A100, and
other Ampere/Ada/Hopper GPUs) without touching `uv.lock`. Requires an NVIDIA
driver that supports CUDA 12.x (check with `nvidia-smi`; driver 525+).

**After running setup_gpu.sh, always use `uv run --no-sync` (or
`export UV_NO_SYNC=1`).** A plain `uv run` re-syncs to the lockfile and
silently reinstalls CPU-only torch.

### Data: Omniglot and ResNet18 features

`scripts/setup.sh` handles all data preparation that can run on CPU:

1. Downloads the two official Omniglot archives from
   `https://raw.githubusercontent.com/brendenlake/omniglot/master/python/`
   (Lake, Salakhutdinov & Tenenbaum, 2015; subject to its own license at that
   repository), validates checksums, and builds `data/omniglot/images.npy`.
2. Creates deterministic split manifests for every experiment config (bursty50,
   bursty50_aug8, paper1600, drawer_bursty50).
3. Generates immutable evaluation banks: standard banks for the original configs,
   drawer-split banks for drawer_bursty50, and Singh-style banks for the
   optimizer study (singh_bursty100 and its derivatives).

To verify the data matches what produced the paper's results, check the hashes
in any `results/drawer50/runs/**/provenance.json`:
- `dataset_split_hash` should start with `64608a90` (drawer split)
- `evaluation_bank_hashes.val` should start with `745f79d2` (drawer eval bank)

For the optimizer study (`results/singh_aug8/runs/**/provenance.json`):
- `dataset_split_hash` should start with `8cdfa90e`
- `evaluation_bank_hashes.val` should start with `8e5f7249`

Training requires frozen ResNet18 features (512-d per image). On a GPU machine,
after running setup.sh and setup_gpu.sh:

```bash
uv run --no-sync python -m icl_dynamics.cli extract-features --device cuda
```

This writes `data/omniglot/features.npy` (~530 MB) and `features_meta.json`.
The ResNet18 uses torchvision's default ImageNet weights. Features are computed
once and reused by all runs. The evaluation banks do not depend on features, so
setup.sh can run before extract-features.

**CUDA driver:** the CUDA 12.8 wheels require a recent NVIDIA driver. Run
`nvidia-smi` to check; driver version 525+ is needed for CUDA 12.x.

**Gradient clipping:** the drawer config sets `gradient_clip_norm: 1e10`, which
is effectively no clipping. The Singh runner
(`src/icl_dynamics/training/singh_runner.py`) does not implement gradient
clipping at all, consistent with the paper's description of "no clipping."

## Experiments

All training commands require a GPU and `uv run --no-sync`. All commands below
assume the repo root as the working directory.

### Optimizer study (Section 3)

53 runs: 3 optimizers x 2 burstiness levels x 3 LR roles x 3 seeds, plus
checks.

```bash
uv run --no-sync python -m icl_dynamics.cli singh-launch jobs \
    --jobs-file configs/singh_final_jobs.json --gpus 8
```

Results land in `runs/singh_bursty*/`. The committed metric logs are in
`results/singh_aug8/runs/`. The 4-layer study used `configs/singh4l_jobs.json`
and `configs/singh4l_sgd_lr_jobs.json`; results in `results/singh4l/`.

### Experiment 1: attention-LR sweep (Section 4)

18 runs: 6 attention LRs x 3 seeds, control LR fixed at 3e-4.

```bash
uv run --no-sync python -m icl_dynamics.cli singh-launch jobs \
    --jobs-file configs/drawer50_adamw_jobs.json --gpus 8
```

Results land in `runs/drawer_bursty50/`. Committed metric logs:
`results/drawer50/runs/`.

### Experiment 2: attention LR x control LR grid (Section 4)

32 runs: 4 attention LRs x 4 control LRs x 2 seeds (8 reused from Experiment 1).

```bash
uv run --no-sync python -m icl_dynamics.cli singh-launch jobs \
    --jobs-file configs/drawer50_lr2d_jobs.json --gpus 8
```

Results land in the same `runs/drawer_bursty50/`. Committed metric logs:
`results/drawer50/runs/`.

### Freeze interventions (Section 5)

26 runs: freeze-control and freeze-attention at selected steps, 5 seeds each,
plus extra-seed baselines.

```bash
uv run --no-sync python -m icl_dynamics.cli singh-launch jobs \
    --jobs-file configs/drawer50_freeze_jobs.json --gpus 8
```

A single freeze run uses the `singh-train` command with `--freeze-group` and
`--freeze-at-step`. Example:

```bash
uv run --no-sync python -m icl_dynamics.cli singh-train \
    --config configs/experiments/drawer_bursty50.yaml \
    --optimizer adamw --lr 0.0001 --control-lr 0.0003 --seed 0 \
    --freeze-group control --freeze-at-step 6250
```

Committed metric logs and configs: `results/drawer50/freeze_runs/`. The freeze-run weights are not published (`weights_index.json` lists what `scripts/export_freeze_weights.py` exported locally); rerun the job file to get them.

### Follow-up: extra seeds and freeze-timing sweep (results pending)

```bash
uv run --no-sync python -m icl_dynamics.cli singh-launch jobs \
    --jobs-file configs/drawer50_seeds_freeze_jobs.json --gpus 8
```

## Circuit analysis

Circuit analysis runs on the exported model weights (safetensors, no optimizer
state). The grid weights are on Hugging Face:
<https://huggingface.co/Bnobvey/icl-lr-race-omniglot>.

Download them (or use `huggingface_hub`), then:

```bash
uv run python scripts/circuit_analysis.py hf_weights \
    --out results/drawer50/circuit
```

where `hf_weights` is the local path to the downloaded HF repo. The script reads
each run's `config.json` and all `step_*.safetensors` files, runs ablations,
attribution, attention patterns, gradient signals, and parameter norms on the
fixed evaluation banks, and writes `circuit.jsonl` per run. It needs the
Omniglot data and features to be set up.

To run on a subset:

```bash
uv run python scripts/circuit_analysis.py hf_weights \
    --out results/drawer50/circuit \
    --runs attn0.001_ctrl0.0003/seed0 attn0.001_ctrl0.0003/seed1
```

For the freeze-run circuit analysis, export the freeze weights first:

```bash
python scripts/export_freeze_weights.py runs/drawer_bursty50 exports/freeze_weights
```

Then run circuit_analysis.py on the exported directory:

```bash
uv run python scripts/circuit_analysis.py exports/freeze_weights \
    --out results/drawer50/circuit_freeze --allow-partial
```

The committed circuit data is in `results/drawer50/circuit/` (grid) and
`results/drawer50/circuit_freeze/` (freeze runs).

## Figures and tables

### Regenerating all paper figures

```bash
bash scripts/make_paper_figs.sh
```

This runs all plot scripts on the committed data (CPU is fine) and copies
outputs to `paper/figs/` with the right names.

Individual scripts can also be run directly (all from the repo root):

```bash
uv run python scripts/plot_drawer50.py results/drawer50
uv run python scripts/plot_lr2d.py results/drawer50
uv run python scripts/plot_circuit.py results/drawer50/circuit --out results/drawer50/figs
uv run python scripts/plot_freeze_circuit.py \
    --freeze results/drawer50/circuit_freeze \
    --grid results/drawer50/circuit \
    --out results/drawer50/figs
uv run python scripts/race_model.py --no-fit
uv run python scripts/plot_task_figure.py --out paper/figs/fig0_task.png
uv run python results/singh_aug8/plot_icl_iwl.py
```

### Paper item to script mapping

| Paper item | Label | Script | Inputs | Copy to paper/figs |
|---|---|---|---|---|
| Figure 1 (task) | `fig:task` | `scripts/plot_task_figure.py` | `data/omniglot/images.npy`, `index.json` | `fig0_task.png` |
| Figure 2 (optimizer study) | `fig:optim` | `results/singh_aug8/plot_icl_iwl.py` | `results/singh_aug8/runs/` | `fig_optim.png` (from `results/singh_aug8/figs/4_icl_vs_iwl_bursty50.png`) |
| Appendix figure (training loss) | `fig:loss` | `scripts/plot_loss.py` | `results/drawer50/runs/` (`train.jsonl`, `validation.jsonl`) | `fig_loss.png` (from `results/drawer50/figs/A_training_loss.png`) |
| Figure 3 (ratio and IWL onset) | `fig:ratio` | `scripts/plot_lr2d.py` | `results/drawer50/runs/` | `fig4.png` (from `5_ratio_and_iwl_onset.png`) |
| Figure 4 (rescue mechanism) | `fig:rescue` | `scripts/plot_circuit.py` | `results/drawer50/circuit/` | `fig6.png` (from `C5_rescue_mechanism.png`) |
| Figure 5 (freeze interventions) | `fig:freeze` | `scripts/plot_freeze.py` | `results/drawer50/freeze_runs/`, `results/drawer50/runs/` (baselines) | `fig9.png` (from `C7_freeze_interventions.png`) |
| Figure B1 (attention norms) | `fig:norms` | `scripts/plot_lr2d.py` | `results/drawer50/runs/` | `fig5.png` (from `8_attention_weight_norms.png`) |
| Figure B2 (path ablations) | `fig:ablate` | `scripts/plot_circuit.py` | `results/drawer50/circuit/` | `fig8.png` (from `C1_ablations_attention_sweep.png`) |
| Figure B3 (sweep curves) | `fig:sweep` | `scripts/plot_drawer50.py` | `results/drawer50/runs/` | `fig1.png` (from `1_icl_iwl_by_lr_log.png`) |
| Figure B4 (race summary) | `fig:solve` | `scripts/plot_circuit.py` | `results/drawer50/circuit/` | `fig7.png` (from `C6_race_summary.png`) |
| Table 1 (grid peak ICL) | `tab:grid` | `scripts/make_tables.py` | `results/drawer50/runs/` | -- |
| Table 2 (freeze) | `tab:freeze` | `scripts/plot_freeze.py` (writes `freeze_summary.md`) | `results/drawer50/freeze_runs/` | -- |
| Table B1 (hyperparameters) | `tab:hparams` | -- | -- | -- |
| Table B2 (evaluations) | `tab:evals` | -- | -- | -- |
| Table B3 (optimizer study) | `tab:optim` | `results/singh_aug8/compute_measures.py` | `results/singh_aug8/runs/` | -- |
| Table B4 (sweep) | `tab:sweep` | `scripts/make_tables.py` | `results/drawer50/runs/` | -- |

Additional result figures in `results/drawer50/figs/` not in the paper:
`2_ciwl_flip_by_lr*.png`, `3_lr_comparison_by_eval*.png`,
`6_lr2d_curves.png`, `7_early_checkpoints.png`,
`4_lr2d_heatmaps.png`,
`9_race_model_*.png`, `C2*_margin_decomposition*.png`,
`C3_gradient_signal_grid.png`, `C4_attention_patterns.png`,
`C8_freeze_circuits.png`.

### Model weights

The attention-LR x control-LR grid weights (32 models, 40 checkpoints each,
safetensors) are at:
<https://huggingface.co/Bnobvey/icl-lr-race-omniglot>

Exported by `scripts/export_weights.py`. The model card is `docs/hf_model_card.md`.

The freeze-run weights are exported by `scripts/export_freeze_weights.py` with
an index at `results/drawer50/freeze_runs/weights_index.json`. These weights are
stored in the repo (metric logs and configs only) and have not been published to
Hugging Face. Full checkpoints with optimizer state exist only on the GCP VM.

## Repo map

| Directory | Contents |
|---|---|
| `src/icl_dynamics/` | Python package: model, data, training, evaluation, CLI |
| `configs/` | Experiment YAML configs, dataset configs, job-list JSONs |
| `scripts/` | Plotting, analysis, export, and setup scripts |
| `data/omniglot/` | Raw + processed Omniglot data (created by setup.sh) |
| `results/drawer50/` | Metric logs, figures, circuit data for the LR study |
| `results/drawer50/freeze_runs/` | Metric logs for the 26 freeze-intervention runs |
| `results/drawer50/circuit/` | Circuit analysis output (grid) |
| `results/drawer50/circuit_freeze/` | Circuit analysis output (freeze runs) |
| `results/singh_aug8/` | Metric logs and figures for the 2-layer optimizer study |
| `results/singh4l/` | Metric logs for the 4-layer optimizer study |
| `gpu_sweep/` | Maitree's standalone optimizer-sweep pipeline (separate `train.py`) |
| `paper/` | LaTeX source and figures |
| `docs/` | Project documentation (start with `docs/OVERVIEW.md`) |
| `tests/` | Unit and integration tests |
| `runs/` | Training output directory (not committed; on the GPU VM) |
| `reports/` | Verification artifacts |
| `logs/` | Job launcher logs |
