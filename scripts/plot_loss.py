"""Training loss next to held-out ICL and IWL for three grid runs.

The point of the figure: training loss falls smoothly throughout, while ICL rises and fades,
so loss alone does not show which strategy the model uses.

Usage: python scripts/plot_loss.py [results/drawer50]
Writes figs/A_training_loss.png under the results directory.
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/drawer50")
OUT = ROOT / "figs"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
ICL, IWL, LOSS = "#2a78d6", "#1baf7a", INK
# (attention LR, control LR, panel title)
RUNS = [
    (1e-3, 3e-4, "attn $10^{-3}$, control $3\\times10^{-4}$\n(ICL rises, then fades)"),
    (1e-4, 3e-4, "attn $10^{-4}$, control $3\\times10^{-4}$\n(no ICL)"),
    (1e-4, 3e-5, "attn $10^{-4}$, control $3\\times10^{-5}$\n(ICL rescued by lower control LR)"),
]
SEEDS = (0, 1)


def find(attn, ctrl, seed):
    for cfg_path in glob.glob(str(ROOT / "runs/**/config.json"), recursive=True):
        cfg = json.load(open(cfg_path))
        o = cfg["optimizer"]
        if (o["lr"] == attn and o["control"]["lr"] == ctrl and cfg["seeds"]["initialization"] == seed
                and not cfg["training"].get("freeze")):
            return Path(cfg_path).parent
    raise FileNotFoundError(f"no run for attn={attn} ctrl={ctrl} seed={seed}")


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_xscale("log")


fig, axes = plt.subplots(2, len(RUNS), figsize=(13, 6.2), sharex=True)
for j, (attn, ctrl, title) in enumerate(RUNS):
    top, bot = axes[0, j], axes[1, j]
    tr_runs, va_runs = [], []
    for seed in SEEDS:
        d = find(attn, ctrl, seed)
        tr_runs.append({r["step"]: r["loss"] for r in map(json.loads, open(d / "train.jsonl"))})
        va_runs.append({r["step"]: r["metrics"] for r in map(json.loads, open(d / "validation.jsonl"))})
    lab = j == 0

    def band(ax, runs, get, colour, label):
        steps = sorted(set.intersection(*[set(r) for r in runs]))
        stack = np.array([[get(r[s]) for s in steps] for r in runs])
        ax.fill_between(steps, stack.min(0), stack.max(0), color=colour, alpha=0.18, lw=0)
        ax.plot(steps, stack.mean(0), color=colour, lw=1.6, label=label if lab else None)

    band(top, tr_runs, lambda v: v, LOSS, "training loss")
    band(bot, va_runs, lambda m: m["icl_heldout"]["restricted_accuracy"], ICL, "ICL, held-out alphabets")
    band(bot, va_runs, lambda m: m["iwl_train"]["full_accuracy"], IWL, "IWL, training drawings")
    top.set_title(title, fontsize=10, color=INK)
    bot.axhline(0.5, color=MUTED, ls=":", lw=1)
    bot.set_ylim(0, 1)
    bot.set_xlabel("training step (log scale)")
    for ax in (top, bot):
        style(ax)
axes[0, 0].set_ylabel("training loss\n(cross-entropy, 7,712 labels)")
axes[1, 0].set_ylabel("accuracy")
fig.text(0.01, 0.005, "Lines: mean over seeds 0-1; bands: min-max.", fontsize=8.5, color=MUTED)
fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
out = OUT / "A_training_loss.png"
fig.savefig(out, dpi=150)
print(out)
