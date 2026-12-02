"""Attention LR x control LR grid as two heatmaps: peak held-out ICL and IWL onset.

Usage: python scripts/plot_grid_heatmap.py [results/drawer50]
Writes figs/grid_heatmap.png under the results directory.
Each cell pools every seed run at that (attention LR, control LR); the number of
seeds is printed in the cell.
"""

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/drawer50")
OUT = ROOT / "figs"
OUT.mkdir(exist_ok=True)

INK, MUTED = "#1f1f1e", "#6b6a66"
ATT = [3e-3, 1e-3, 3e-4, 1e-4]  # rows, top to bottom
CTRL = [3e-5, 1e-4, 3e-4, 1e-3]  # columns, left to right
# One-hue sequential ramps (light = low). Blue for ICL; orange (next categorical slot) for IWL onset.
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
ORANGES = LinearSegmentedColormap.from_list(
    "oranges", ["#fef1e9", "#fcd3bb", "#f9ad85", "#f47230", "#c85219", "#8a3510"])


def tex(v):
    m, e = f"{v:.0e}".split("e")
    m, e = int(m), int(e)
    return f"$10^{{{e}}}$" if m == 1 else f"${m}\\times10^{{{e}}}$"


peaks, onsets = defaultdict(list), defaultdict(list)
for cfg_path in glob.glob(str(ROOT / "runs/**/config.json"), recursive=True):
    cfg = json.load(open(cfg_path))
    if cfg["training"].get("freeze"):
        continue
    key = (cfg["optimizer"]["lr"], cfg["optimizer"]["control"]["lr"])
    recs = [json.loads(line) for line in open(Path(cfg_path).with_name("validation.jsonl"))]
    peaks[key].append(max(r["metrics"]["icl_heldout"]["restricted_accuracy"] for r in recs))
    onset = next((r["step"] for r in recs if r["metrics"]["iwl_train"]["full_accuracy"] >= 0.1), np.nan)
    onsets[key].append(onset)


def cell(d, a, c):
    for (ka, kc), v in d.items():
        if np.isclose(ka, a) and np.isclose(kc, c):
            return v
    return []


fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
panels = [
    (axes[0], peaks, BLUES, 0.5, 1.0, "Peak held-out ICL (chance 0.5)"),
    (axes[1], onsets, ORANGES, None, None, "Step at which IWL on training drawings reaches 0.1"),
]
for ax, data, cmap, vmin, vmax, title in panels:
    mean = np.full((4, 4), np.nan)
    for i, a in enumerate(ATT):
        for j, c in enumerate(CTRL):
            v = cell(data, a, c)
            if v:
                mean[i, j] = np.nanmean(v)
    if data is onsets:
        z = np.log10(mean)  # onset spans 6k-130k: colour on a log scale, lighter = later
        im = ax.imshow(-z, cmap=cmap, vmin=-np.nanmax(z), vmax=-np.nanmin(z) + 0.15)
    else:
        im = ax.imshow(mean, cmap=cmap, vmin=vmin, vmax=vmax)
    for i, a in enumerate(ATT):
        for j, c in enumerate(CTRL):
            v = cell(data, a, c)
            if not v:
                continue
            shade = im.norm(im.get_array()[i, j])
            colour = "white" if shade > 0.55 else INK
            if data is peaks:
                sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
                txt = f"{np.mean(v):.2f}\n±{sd:.2f} ({len(v)})"
            else:
                txt = f"{np.nanmean(v) / 1e3:.0f}k"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9.5, color=colour, linespacing=1.2)
    if data is peaks:  # outline the cells where attention LR = control LR: (row 1, col 3), (2, 2), (3, 1)
        for i, j in [(1, 3), (2, 2), (3, 1)]:
            ax.add_patch(plt.Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, edgecolor=INK,
                                       linewidth=1.3, linestyle=(0, (3, 2))))
    ax.set_xticks(range(4), [tex(c) for c in CTRL])
    ax.set_yticks(range(4), [tex(a) + (" (unstable)" if a == 3e-3 else "") for a in ATT])
    ax.set_xlabel("control learning rate", color=INK)
    ax.set_ylabel("attention learning rate", color=INK)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.tick_params(length=0, labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
fig.text(0.01, 0.01, "Left: mean ± s.d. over seeds (number of seeds); dashed outline = attention LR equal to control LR. "
         "Right: mean over seeds; darker = earlier.", fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = OUT / "grid_heatmap.png"
fig.savefig(out, dpi=150)
print(out)
