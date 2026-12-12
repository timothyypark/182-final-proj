"""One-panel poster figure: the ICL/IWL trade-off at AdamW attention LR 1e-3 (control LR 3e-4).

Usage: python scripts/plot_tradeoff_single.py [results/drawer50]
Writes figs/tradeoff_lr1e-3.png under the results directory.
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
ATTN_LR, CTRL_LR = 1e-3, 3e-4

INK, MUTED, GRID, BG = "#1f1f1e", "#6b6a66", "#e4e3df", "#fbfaf8"
# (eval, metric key, label, color, linestyle)
LINES = [
    ("icl_heldout", "restricted_accuracy", "ICL, held-out alphabets", "#2a78d6", "-"),
    ("iwl_train", "full_accuracy", "IWL, training drawings", "#1baf7a", "-"),
    ("iwl_val", "full_accuracy", "IWL, held-out drawings", "#eda100", "--"),
]

seeds = []  # list of {step: metrics}
for f in glob.glob(str(ROOT / "runs/**/validation.jsonl"), recursive=True):
    cfg = json.load(open(f.replace("validation.jsonl", "config.json")))
    if cfg["training"].get("freeze"):
        continue
    if not (np.isclose(cfg["optimizer"]["lr"], ATTN_LR) and np.isclose(cfg["optimizer"]["control"]["lr"], CTRL_LR)):
        continue
    recs = [json.loads(line) for line in open(f)]
    step0 = Path(f).with_name("step0_validation.json")
    if step0.exists():
        recs = [json.loads(step0.read_text())] + recs
    seeds.append({r["step"]: r["metrics"] for r in recs})

steps = sorted(set.intersection(*(set(s) for s in seeds)))
steps = [s for s in steps if s > 0]  # log x-axis
x = np.array(steps)
print(f"{len(seeds)} seeds, {len(steps)} shared eval steps, last step {steps[-1]}")

fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
curves = {}
for ev, key, label, col, ls in LINES:
    y = np.array([[s[t][ev][key] for t in steps] for s in seeds])
    mean = y.mean(0)
    curves[ev] = mean
    ax.fill_between(x, y.min(0), y.max(0), color=col, alpha=0.15, linewidth=0)
    ax.plot(x, mean, color=col, linestyle=ls, linewidth=2.4, label=label)

ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1.1)
ax.text(x[-1] * 0.97, 0.465, "ICL chance", ha="right", fontsize=8.5, color=MUTED)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10)
ax.set_xscale("log")
ax.set_xlim(x[0], x[-1])
ax.set_ylim(0, 1.02)
ax.set_xlabel("training step (log scale)", color=INK, fontsize=11)
ax.set_ylabel("accuracy", color=INK, fontsize=11)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(MUTED)
ax.tick_params(colors=MUTED, labelsize=9)
ax.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
fig.text(0.01, 0.01, f"Line: mean of {len(seeds)} seeds; band: min-max. ICL scored over the 2 context labels "
         "(chance 0.5); IWL over all 7,712 labels.", fontsize=8, color=MUTED)

fig.tight_layout(rect=(0, 0.03, 1, 1))
out = OUT / "tradeoff_lr1e-3.png"
fig.savefig(out, dpi=250, bbox_inches="tight")
print("wrote", out)
