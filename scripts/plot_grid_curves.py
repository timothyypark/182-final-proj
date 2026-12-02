"""ICL and IWL over training for every cell of the attention LR x control LR grid.

Usage: python scripts/plot_grid_curves.py [results/drawer50]
Writes figs/grid_curves.png under the results directory.
Rows: attention LR (high at top). Columns: control LR. Thick line: mean over seeds at the
steps every seed reached; thin lines: individual seeds.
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

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/drawer50")
OUT = ROOT / "figs"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
ATT = [3e-3, 1e-3, 3e-4, 1e-4]
CTRL = [3e-5, 1e-4, 3e-4, 1e-3]
SERIES = [  # (eval, key, label, colour, linestyle)
    ("icl_heldout", "restricted_accuracy", "ICL, held-out alphabets", "#2a78d6", "-"),
    ("iwl_train", "full_accuracy", "IWL, training drawings", "#1baf7a", "-"),
    ("iwl_val", "full_accuracy", "IWL, held-out drawings", "#eda100", "--"),
]


def tex(v):
    m, e = f"{v:.0e}".split("e")
    m, e = int(m), int(e)
    return f"$10^{{{e}}}$" if m == 1 else f"${m}\\times10^{{{e}}}$"


runs = defaultdict(list)  # (attn, ctrl) -> list of {step: metrics}
for cfg_path in glob.glob(str(ROOT / "runs/**/config.json"), recursive=True):
    cfg = json.load(open(cfg_path))
    if cfg["training"].get("freeze"):
        continue
    a, c = cfg["optimizer"]["lr"], cfg["optimizer"]["control"]["lr"]
    recs = [json.loads(line) for line in open(Path(cfg_path).with_name("validation.jsonl"))]
    key = next(((ka, kc) for ka in ATT for kc in CTRL if np.isclose(ka, a) and np.isclose(kc, c)), None)
    if key:
        runs[key].append({r["step"]: r["metrics"] for r in recs})

fig, axes = plt.subplots(4, 4, figsize=(13, 9.5), sharex=True, sharey=True)
for i, a in enumerate(ATT):
    for j, c in enumerate(CTRL):
        ax = axes[i, j]
        rs = runs.get((a, c), [])
        common = sorted(set.intersection(*[set(r) for r in rs])) if rs else []
        for ev, k, label, colour, ls in SERIES:
            for r in rs:
                st = sorted(r)
                ax.plot(st, [r[s][ev][k] for s in st], color=colour, lw=0.6, alpha=0.35, ls=ls)
            if common:
                ax.plot(common, [np.mean([r[s][ev][k] for r in rs]) for s in common], color=colour, lw=1.8,
                        ls=ls, label=label if (i, j) == (0, 0) else None)
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (1, 2)))
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.grid(color=GRID, lw=0.7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
        if np.isclose(a, c):  # equal learning rates
            ax.set_facecolor("#f2f1ee")
        ax.text(0.03, 0.96, f"{len(rs)} seeds", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")
        if i == 0:
            ax.set_title(f"control LR {tex(c)}", fontsize=10.5, color=INK)
        if j == 0:
            ax.set_ylabel(f"attention LR {tex(a)}" + ("\n(unstable)" if a == 3e-3 else "") + "\n\naccuracy",
                          fontsize=9.5, color=INK)
        if i == 3:
            ax.set_xlabel("training step (log scale)", fontsize=9, color=INK)
fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.005, "Thick lines: mean over seeds; thin lines: individual seeds. Shaded panels: attention LR equal "
         "to control LR. Dotted: ICL chance (0.5). ICL is scored over the two context labels, IWL over all 7,712 labels.",
         fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 0.97))
out = OUT / "grid_curves.png"
fig.savefig(out, dpi=150)
print(out)
