"""Final-step metrics as a function of learning rate, per optimizer, with seeds.

  python lr_grid.py --pb 1.0 --out figs/lr_grid_pb1.0.png

Seed 0 comes from the sweep directory, further seeds from runs/final_pb<pb>/.
Each dot is one run; the line is the mean over seeds. Metrics are averaged over
the last 5k steps of training.
"""
import argparse, glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from summarize import load, final_loss, COLORS, NAMES, OPTS

PANELS = [("loss", "Final training loss"), ("icl/acc2way", "ICL accuracy (held-out, 2-way)"),
          ("iwl/acc", "IWL accuracy"), ("override/acc2way", "Override: follows context"),
          ("override/follows_weights", "Override: answers memorised label"),
          ("icl_peak", "Peak ICL accuracy during training")]

p = argparse.ArgumentParser()
p.add_argument("--pb", required=True); p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=100000)
a = p.parse_args()
sweep = "runs/sweep" if a.pb == "0.5" else f"runs/sweep_pb{a.pb}"
runs = [load(d) for d in glob.glob(f"{sweep}/*") + glob.glob(f"runs/final_pb{a.pb}/*")
        if os.path.exists(os.path.join(d, "log.jsonl"))]
runs = [r for r in runs if r["done"] and not r["diverged"]]

def metric(r, key):
    if key == "loss":
        return final_loss(r)
    if key == "icl_peak":
        return max(e["icl/acc2way"] for e in r["evals"])
    return float(np.mean([e[key] for e in r["evals"] if e["step"] > a.steps - 5000]))

fig, axes = plt.subplots(2, 3, figsize=(17, 9))
rows = []
for opt in OPTS:
    by_lr = {}
    for r in runs:
        if r["cfg"]["opt"] == opt:
            by_lr.setdefault(r["cfg"]["lr"], []).append(r)
    lrs = sorted(by_lr)
    for ax, (key, title) in zip(axes.flat, PANELS):
        vals = [[metric(r, key) for r in by_lr[lr]] for lr in lrs]
        ax.plot(lrs, [np.mean(v) for v in vals], "-", color=COLORS[opt], lw=2, label=NAMES[opt])
        for lr, v in zip(lrs, vals):
            ax.plot([lr] * len(v), v, "o", color=COLORS[opt], ms=4, alpha=0.6)
        ax.set_xscale("log"); ax.set_title(title, fontsize=11); ax.grid(alpha=0.25)
        ax.set_xlabel("learning rate (Transformer matrices)")
        if key == "loss":
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.02, 1.02)
    for lr in lrs:
        rs = by_lr[lr]
        rows.append(f"| {NAMES[opt]} | {lr:g} | {len(rs)} | " + " | ".join(
            f"{np.mean([metric(r, k) for r in rs]):.3f}" for k, _ in PANELS) + " |")
axes[0, 0].legend()
fig.suptitle(f"{float(a.pb):.0%} bursty training: metrics at {a.steps // 1000}k steps vs learning rate")
fig.tight_layout(); fig.savefig(a.out, dpi=110)
table = "\n".join(["| optimizer | lr | seeds | " + " | ".join(t for _, t in PANELS) + " |",
                   "|---|---|---|" + "---|" * len(PANELS)] + rows)
open(a.out.replace(".png", ".md"), "w").write(table + "\n"); print(table)
