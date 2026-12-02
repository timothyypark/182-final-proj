"""Plot ICL/IWL curves for the drawer/alphabet AdamW 50% bursty LR sweep.

Usage: python scripts/plot_drawer50.py [results/drawer50]
Writes figs/ under the results directory.
"""

import collections
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/drawer50")
OUT = ROOT / "figs"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
# (eval, metric key, label, color, linestyle). Colors: validated categorical slots 1-4;
# dashed = held-out drawings/known characters, as secondary encoding beside color.
MAIN = [
    ("icl_heldout", "restricted_accuracy", "ICL, held-out alphabets", "#2a78d6", "-"),
    ("icl_known", "restricted_accuracy", "ICL, known chars (new drawings)", "#eb6834", "--"),
    ("iwl_train", "full_accuracy", "IWL, training drawings", "#1baf7a", "-"),
    ("iwl_val", "full_accuracy", "IWL, held-out drawings", "#eda100", "--"),
]
AUX = [
    ("ciwl_val", "restricted_accuracy", "CIWL (held-out drawings)", "#2a78d6", "-"),
    ("flip_val", "restricted_accuracy", "Flip (held-out drawings)", "#eb6834", "--"),
    ("icl_heldout", "restricted_accuracy", "ICL, held-out alphabets", "#1baf7a", ":"),
]

runs = collections.defaultdict(list)  # lr -> list of {eval: (steps, values)}
for f in glob.glob(str(ROOT / "runs/**/validation.jsonl"), recursive=True):
    cfg = json.load(open(f.replace("validation.jsonl", "config.json")))
    if cfg["optimizer"]["control"]["lr"] != 3e-4:  # 1D sweep only; the 2D grid is plotted by plot_lr2d.py
        continue
    lr = cfg["optimizer"]["lr"]
    recs = [json.loads(line) for line in open(f)]
    step0 = Path(f).with_name("step0_validation.json")  # step-0 checkpoint eval (scripts/eval_step0.py)
    if step0.exists():
        recs = [json.loads(step0.read_text())] + recs
    steps = np.array([r["step"] for r in recs])
    runs[lr].append({(e, k): (steps, np.array([r["metrics"][e][k] for r in recs])) for e in
                     {x[0] for x in MAIN + AUX} for k in ("restricted_accuracy", "full_accuracy")
                     if k in recs[0]["metrics"][e]})
lrs = sorted(runs)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def set_x(ax, scale):
    if scale == "log":
        ax.set_xscale("log")
    else:
        ax.set_xlim(0, 625_000)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}k"))


def panel_grid(series, title, fname, chance=True, scale="linear"):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True, sharey=True)
    for ax, lr in zip(axes.flat, lrs):
        style(ax)
        if chance:
            ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
        for e, k, label, color, ls in series:
            curves = [r[(e, k)] for r in runs[lr]]
            if scale == "log":  # step 0 has no place on a log axis
                curves = [(st[st > 0], v[st > 0]) for st, v in curves]
            for steps, v in curves:
                ax.plot(steps, v, color=color, linestyle=ls, linewidth=0.7, alpha=0.3)
            min_len = min(len(v) for _, v in curves)
            steps = curves[0][0][-min_len:]
            mean = np.mean([v[-min_len:] for _, v in curves], axis=0)
            ax.plot(steps, mean, color=color, linestyle=ls, linewidth=2, label=label)
        set_x(ax, scale)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"AdamW LR {lr:g}", fontsize=10, color=INK, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("training step", fontsize=9, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy", fontsize=9, color=INK)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Thick = mean, thin = individual seeds. ICL/CIWL/Flip scored over the "
             "2 context labels (chance 0.5, dotted); IWL over all 7,712 labels (chance ~0).",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)


def by_eval(series, fname, scale="linear"):
    """One panel per eval, LRs as small-multiple rows would be too many lines; use mean only, labeled."""
    fig, axes = plt.subplots(1, len(series), figsize=(4.4 * len(series), 3.8), sharey=True)
    for ax, (e, k, label, _, _) in zip(axes, series):
        style(ax)
        for i, lr in enumerate(lrs):
            curves = [r[(e, k)] for r in runs[lr]]
            if scale == "log":  # step 0 has no place on a log axis
                curves = [(st[st > 0], v[st > 0]) for st, v in curves]
            min_len = min(len(v) for _, v in curves)
            mean = np.mean([v[-min_len:] for _, v in curves], axis=0)
            shade = plt.cm.Blues(0.35 + 0.6 * i / (len(lrs) - 1))
            ax.plot(curves[0][0][-min_len:], mean, color=shade, linewidth=1.8, label=f"{lr:g}")
        set_x(ax, scale)
        ax.set_ylim(0, 1.02)
        ax.set_title(label, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("training step", fontsize=9, color=INK)
    axes[0].set_ylabel("accuracy (mean over seeds)", fontsize=9, color=INK)
    axes[-1].legend(title="AdamW LR", fontsize=8, title_fontsize=8, frameon=False, loc="upper left",
                    bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)


for scale, suffix in (("linear", ""), ("log", "_log")):
    panel_grid(MAIN, "ICL vs IWL by learning rate (2-layer, 50% bursty, drawer/alphabet split)",
               f"1_icl_iwl_by_lr{suffix}.png", scale=scale)
    panel_grid(AUX, "CIWL and Flip by learning rate (held-out drawings)", f"2_ciwl_flip_by_lr{suffix}.png", scale=scale)
    by_eval(MAIN, f"3_lr_comparison_by_eval{suffix}.png", scale=scale)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
