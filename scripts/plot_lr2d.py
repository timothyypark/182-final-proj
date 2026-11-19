"""Figures for the attention-LR x control-LR grid and the fine early-checkpoint evals.

Usage: python scripts/plot_lr2d.py [results/drawer50]
Reads runs/**/validation.jsonl (+ step0_validation.json) and runs/**/checkpoint_evals.jsonl.
Writes figs/4_* .. figs/8_* under the results directory.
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
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
ATT = [1e-4, 3e-4, 1e-3, 3e-3]
CTRL = [3e-5, 1e-4, 3e-4, 1e-3]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def kfmt(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}k"))


# ---- load ----
runs = []
for f in glob.glob(str(ROOT / "runs/**/validation.jsonl"), recursive=True):
    cfg = json.load(open(f.replace("validation.jsonl", "config.json")))
    recs = [json.loads(line) for line in open(f)]
    step0 = Path(f).with_name("step0_validation.json")
    if step0.exists():
        recs = [json.loads(step0.read_text())] + recs
    ck = Path(f).with_name("checkpoint_evals.jsonl")
    ckpts = [json.loads(line) for line in open(ck) if line.strip()] if ck.exists() else []
    runs.append(dict(att=cfg["optimizer"]["lr"], ctrl=cfg["optimizer"]["control"]["lr"],
                     seed=cfg["seeds"]["initialization"], recs=recs, ckpts=ckpts))


def series(recs, ev, key):
    return np.array([r["step"] for r in recs]), np.array([r["metrics"][ev][key] for r in recs])


def grid_runs(a, c):
    return [r for r in runs if np.isclose(r["att"], a) and np.isclose(r["ctrl"], c) and r["seed"] in (0, 1)]


def first_at(recs, ev, key, thr):
    s, v = series(recs, ev, key)
    hit = np.nonzero(v >= thr)[0]
    return s[hit[0]] if len(hit) else np.nan


# ---- 4: heatmaps over the grid ----
def heatmap(ax, values, title, fmt, cmap, vmin, vmax, note=None):
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.set_xticks(range(len(CTRL)), [f"{c:g}" for c in CTRL])
    ax.set_yticks(range(len(ATT)), [f"{a:g}" for a in ATT])
    ax.set_xlabel("control LR (embeddings, output layer)", fontsize=9, color=INK)
    ax.set_ylabel("attention LR", fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for i in range(len(ATT)):
        for j in range(len(CTRL)):
            v = values[i, j]
            rgb = plt.get_cmap(cmap)(np.clip((v - vmin) / (vmax - vmin), 0, 1))[:3] if np.isfinite(v) else (1, 1, 1)
            dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.5
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=9, color="white" if dark else INK)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


peak = np.full((4, 4), np.nan)
iwl_on = np.full((4, 4), np.nan)
iwl_fin = np.full((4, 4), np.nan)
for i, a in enumerate(ATT):
    for j, c in enumerate(CTRL):
        g = grid_runs(a, c)
        peak[i, j] = np.mean([series(r["recs"], "icl_heldout", "restricted_accuracy")[1].max() for r in g])
        iwl_on[i, j] = np.nanmean([first_at(r["recs"], "iwl_train", "full_accuracy", 0.1) for r in g])
        iwl_fin[i, j] = np.mean([series(r["recs"], "iwl_train", "full_accuracy")[1][-1] for r in g])

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
heatmap(axes[0], peak, "Peak ICL, held-out alphabets (chance 0.5)", lambda v: f"{v:.2f}", "Blues", 0.5, 1.0)
heatmap(axes[1], iwl_on / 1e3, "Step when IWL (training drawings) first reaches 0.1", lambda v: f"{v:.0f}k",
        "Blues_r", 0, 130)
heatmap(axes[2], iwl_fin, "Final IWL, training drawings", lambda v: f"{v:.2f}", "Blues", 0.4, 1.0)
for ax in axes:  # diagonal = equal attention/control LR ratio
    # attention LR == control LR at cells (row 0, col 1), (1, 2), (2, 3): the line y = x - 1
    ax.plot([0.5, 3.5], [-0.5, 2.5], color=ORANGE, linewidth=1.2, linestyle="--")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.5, 3.5)
fig.suptitle("Attention LR x control LR grid (AdamW, 50% bursty, mean of seeds 0-1)", fontsize=12, color=INK,
             x=0.01, ha="left")
fig.text(0.01, 0.01, "Dashed orange line: attention LR = 1x control LR (cells on a diagonal share the same ratio).",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(OUT / "4_lr2d_heatmaps.png", dpi=150)
plt.close(fig)

# ---- 5: peak ICL vs LR ratio, and IWL onset vs control LR ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
ax = axes[0]
style(ax)
markers = {1e-4: "o", 3e-4: "s", 1e-3: "^", 3e-3: "D"}
cols = {1e-4: BLUE, 3e-4: ORANGE, 1e-3: AQUA, 3e-3: YELLOW}
for i, a in enumerate(ATT):
    ratio = [a / c for c in CTRL]
    ax.plot(ratio, peak[i], marker=markers[a], color=cols[a], linewidth=1.5, markersize=8,
            label=f"attention LR {a:g}")
ax.set_xscale("log")
ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
ax.set_xlabel("attention LR / control LR", fontsize=9, color=INK)
ax.set_ylabel("peak held-out ICL", fontsize=9, color=INK)
ax.set_title("ICL appears once attention LR is a few x the control LR", fontsize=10, color=INK, loc="left")
ax.legend(fontsize=8, frameon=False)
ax = axes[1]
style(ax)
for i, a in enumerate(ATT):
    ax.plot(CTRL, iwl_on[i], marker=markers[a], color=cols[a], linewidth=1.5, markersize=8,
            label=f"attention LR {a:g}")
ref = iwl_on[1, 2] * (3e-4 / np.array(CTRL))
ax.plot(CTRL, ref, color=MUTED, linestyle="--", linewidth=1, label="slope -1 (onset ~ 1/control LR)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("control LR", fontsize=9, color=INK)
ax.set_ylabel("step when IWL-train first reaches 0.1", fontsize=9, color=INK)
ax.set_title("IWL timing is set by the control LR", fontsize=10, color=INK, loc="left")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "5_ratio_and_iwl_onset.png", dpi=150)
plt.close(fig)

# ---- 6: grid curves (4x4 small multiples) ----
fig, axes = plt.subplots(4, 4, figsize=(15, 12), sharex=True, sharey=True)
for i, a in enumerate(reversed(ATT)):
    for j, c in enumerate(CTRL):
        ax = axes[i, j]
        style(ax)
        ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
        for ev, key, label, color, ls in [("icl_heldout", "restricted_accuracy", "ICL, held-out alphabets", BLUE, "-"),
                                          ("iwl_train", "full_accuracy", "IWL, training drawings", AQUA, "-"),
                                          ("iwl_val", "full_accuracy", "IWL, held-out drawings", YELLOW, "--")]:
            for r in grid_runs(a, c):
                s, v = series(r["recs"], ev, key)
                ax.plot(s, v, color=color, linestyle=ls, linewidth=1.3,
                        label=label if r["seed"] == 0 else None)
        ax.set_xlim(0, 625_000)
        ax.set_ylim(0, 1.02)
        kfmt(ax)
        ax.set_title(f"attn {a:g} | ctrl {c:g}  (ratio {a/c:.2g})", fontsize=9, color=INK, loc="left")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("Curves for every grid cell (rows: attention LR, high at top; columns: control LR). "
             "Both seeds drawn.", fontsize=12, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT / "6_lr2d_curves.png", dpi=130)
plt.close(fig)

# ---- 7 + 8: fine early checkpoints for the 1D sweep (control LR 3e-4) ----
early = [r for r in runs if r["ckpts"]]
lrs = sorted({r["att"] for r in early})
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
for ax, lr in zip(axes.flat, lrs):
    style(ax)
    ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
    for ev, key, label, color, ls in [("icl_heldout", "restricted_accuracy", "ICL, held-out alphabets", BLUE, "-"),
                                      ("ciwl_val", "restricted_accuracy", "CIWL, held-out drawings", ORANGE, "--"),
                                      ("iwl_train", "full_accuracy", "IWL, training drawings", AQUA, "-")]:
        for r in [r for r in early if r["att"] == lr]:
            s, v = series(r["ckpts"], ev, key)
            m = s > 0
            ax.plot(s[m], v[m], color=color, linestyle=ls, linewidth=1.3, marker="o", markersize=2.5,
                    label=label if r["seed"] == 0 else None)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"attention LR {lr:g} (control 3e-4)", fontsize=10, color=INK, loc="left")
for ax in axes[1]:
    ax.set_xlabel("training step (log)", fontsize=9, color=INK)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("First 40k steps at fine resolution (re-evaluated saved checkpoints; 3 seeds each)", fontsize=12,
             color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(OUT / "7_early_checkpoints.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.6))
style(ax)
ends = []
for k, lr in enumerate(lrs):
    shade = plt.cm.Blues(0.35 + 0.6 * k / (len(lrs) - 1))
    curves = []
    for r in [r for r in early if r["att"] == lr]:
        s = np.array([c["step"] for c in r["ckpts"]])
        n = np.array([sum(v ** 2 for name, v in c["param_norms"].items() if ".attention." in name) ** 0.5
                      for c in r["ckpts"]])
        curves.append(n)
    mean = np.mean(curves, axis=0)
    m = s > 0
    ax.plot(s[m], mean[m], color=shade, linewidth=2)
    ends.append((mean[m][-1], f"{lr:g}", s[m][-1]))
ys = []  # direct labels, spread apart so close lines don't overlap (min gap 16% in log space)
for y, label, x in sorted(ends):
    y = max(y, ys[-1] * 1.16) if ys else y
    ys.append(y)
    ax.text(x * 1.08, y, label, fontsize=8, color=INK, va="center")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("training step (log)", fontsize=9, color=INK)
ax.set_ylabel("norm of all attention weights (log)", fontsize=9, color=INK)
ax.set_title("Attention weights grow fast at high attention LR (labels = attention LR)", fontsize=10,
             color=INK, loc="left")
fig.tight_layout()
fig.savefig(OUT / "8_attention_weight_norms.png", dpi=150)
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("[4-8]_*.png")))
