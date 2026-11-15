"""Plot training curves for a set of runs.

  python plot.py runs/sweep/* --out figs/sweep.png
  python plot.py runs/sweep/* --out figs/sweep_vs_loss.png --x loss

--x step : metrics against training step
--x loss : metrics against (smoothed) training loss, to compare optimizers at
           matched loss rather than matched step count
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = [
    ("train_loss", "Training loss"),
    ("icl/acc2way", "ICL accuracy (held-out classes, 2-way)"),
    ("iwl/acc", "IWL accuracy (trained classes, no context match)"),
    ("override/acc2way", "Context override (follows swapped context labels)"),
    ("override/follows_weights", "Context override (answers memorised label)"),
    ("bursty/acc", "Bursty training-distribution accuracy"),
]
COLORS = {"adamw": "#2a78d6", "sgd": "#eb6834", "muon": "#1baf7b"}


def load(run):
    train, evals = [], []
    with open(os.path.join(run, "log.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            (train if r["kind"] == "train" else evals if r["kind"] == "eval" else []).append(r)
    cfg = json.load(open(os.path.join(run, "config.json")))
    return cfg, train, evals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--x", choices=["step", "loss"], default="step")
    p.add_argument("--logx", action="store_true")
    p.add_argument("--title", default="")
    args = p.parse_args()

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    per_opt = {}
    for run in sorted(args.runs):
        if not os.path.exists(os.path.join(run, "log.jsonl")):
            continue
        cfg, train, evals = load(run)
        if not train or not evals:
            continue
        k = per_opt[cfg["opt"]] = per_opt.get(cfg["opt"], 0) + 1
        style = dict(color=COLORS[cfg["opt"]], ls=["-", "--", ":", "-."][(k - 1) % 4],
                     lw=1.6, label=os.path.basename(run.rstrip("/")))
        ts = np.array([r["step"] for r in train])
        tl = np.array([r["loss"] for r in train])
        es = np.array([r["step"] for r in evals])
        # training loss at each eval step (mean of the 5 log windows before it)
        loss_at = np.array([tl[max(0, i - 5):max(1, i)].mean()
                            for i in np.searchsorted(ts, es, side="right")])
        for ax, (key, title) in zip(axes.flat, PANELS):
            if key == "train_loss":
                ax.plot(ts, tl, **style)
                ax.set_xlabel("step")
            else:
                y = np.array([r.get(key, np.nan) for r in evals])
                ax.plot(es if args.x == "step" else loss_at, y, **style)
                ax.set_xlabel("step" if args.x == "step" else "training loss")
                if args.x == "loss":
                    ax.invert_xaxis() if not ax.xaxis_inverted() else None
                ax.set_ylim(-0.02, 1.02)
            if args.logx and (key == "train_loss" or args.x == "step"):
                ax.set_xscale("log")
            ax.set_title(title, fontsize=11)
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    if args.title:
        fig.suptitle(args.title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
