#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

R=results/drawer50
P=paper/figs
mkdir -p "$P"

echo "--- Experiment 1 figures (attention-LR sweep) ---"
uv run python scripts/plot_drawer50.py "$R"

echo "--- Experiment 2 figures (LR grid, early checkpoints, norms) ---"
uv run python scripts/plot_lr2d.py "$R"

echo "--- Circuit analysis figures (C1-C6) ---"
uv run python scripts/plot_circuit.py "$R/circuit" --out "$R/figs"

echo "--- Freeze circuit figures (C8) ---"
uv run python scripts/plot_freeze_circuit.py --freeze "$R/circuit_freeze" --grid "$R/circuit" --out "$R/figs"

echo "--- Race model figures ---"
uv run python scripts/race_model.py --no-fit

echo "--- Task figure ---"
uv run python scripts/plot_task_figure.py --out "$P/fig0_task.png"

echo "--- Model diagram ---"
uv run python scripts/plot_model_diagram.py

echo "--- Optimizer study figure ---"
uv run python results/singh_aug8/plot_icl_iwl.py

echo "--- Grid figures, training loss, freeze summary and timing ---"
uv run python scripts/plot_grid_curves.py "$R"
uv run python scripts/plot_grid_heatmap.py "$R"
uv run python scripts/plot_loss.py "$R"
uv run python scripts/plot_freeze.py --runs results/drawer50/freeze_runs --baselines results/drawer50/runs --out "$R/figs" --conditions original
uv run python scripts/plot_freeze_parts.py --freeze results/drawer50/freeze_runs --baselines results/drawer50/runs/drawer_bursty50 --out "$R/figs"
uv run python scripts/plot_freeze_timing.py --freeze results/drawer50/freeze_runs --baselines results/drawer50/runs --circuit "$R/circuit/attn0.0001_ctrl0.0003" --out "$R/figs"

echo "--- Copying the figures the paper uses to paper/figs ---"
cp "$R/figs/1_icl_iwl_by_lr_log.png"          "$P/fig1.png"               # Figure 2: attention-LR sweep
cp "$R/figs/grid_curves.png"                  "$P/fig_grid_curves.png"    # Figure 3: LR grid curves
cp "$R/figs/C9_freeze_timing.png"             "$P/fig_freeze_timing.png"  # Figure 4: freeze timing
cp "$R/figs/C10_freeze_parts.png"             "$P/fig_freeze_parts.png"   # Figure 6: freezing parts of the control group
cp "$R/figs/grid_heatmap.png"                 "$P/fig_grid.png"           # Appendix: grid heatmap
cp results/singh_aug8/figs/4_icl_vs_iwl_bursty50.png "$P/fig_optim.png"   # Appendix: optimizer study
cp "$R/figs/A_training_loss.png"              "$P/fig_loss.png"           # Appendix: training loss
cp "$R/figs/C1_ablations_attention_sweep.png" "$P/fig8.png"               # Appendix: path ablations

echo "--- Tables ---"
uv run python scripts/make_tables.py "$R"

echo "--- Done ---"
ls -1 "$P"/*.png
