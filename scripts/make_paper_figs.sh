#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

R=results/drawer50
P=paper/figs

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

echo "--- Optimizer study figure ---"
uv run python results/singh_aug8/plot_icl_iwl.py

echo "--- Copying to paper/figs ---"
cp "$R/figs/1_icl_iwl_by_lr_log.png"       "$P/fig1.png"
cp "$R/figs/5_ratio_and_iwl_onset.png"      "$P/fig4.png"
cp "$R/figs/8_attention_weight_norms.png"    "$P/fig5.png"
cp "$R/figs/C5_rescue_mechanism.png"         "$P/fig6.png"
cp "$R/figs/C6_race_summary.png"             "$P/fig7.png"
cp "$R/figs/C1_ablations_attention_sweep.png" "$P/fig8.png"
cp results/singh_aug8/figs/4_icl_vs_iwl_bursty50.png "$P/fig_optim.png"
uv run python scripts/plot_loss.py "$R"
cp "$R/figs/A_training_loss.png"             "$P/fig_loss.png"
uv run python scripts/plot_freeze.py --runs results/drawer50/freeze_runs --baselines results/drawer50/runs --out "$R/figs" --conditions original
cp "$R/figs/C7_freeze_interventions.png"     "$P/fig9.png"
uv run python scripts/plot_freeze_timing.py --freeze results/drawer50/freeze_runs --baselines results/drawer50/runs --circuit "$R/circuit/attn0.0001_ctrl0.0003" --out "$R/figs"
cp "$R/figs/C9_freeze_timing.png"            "$P/fig_freeze_timing.png"

echo "--- Tables ---"
uv run python scripts/make_tables.py "$R"

echo "--- Done ---"
ls -1 "$P"/*.png
