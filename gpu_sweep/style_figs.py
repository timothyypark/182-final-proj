"""Presentation figures: ICL vs IWL per optimizer and LR role, mean of seeds with min-max band.

  python style_figs.py

LR roles per optimizer (chosen from the 100k-step sweep, mean over 3 seeds):
  peak-ICL LR          highest peak 2-way ICL accuracy during training
  memorization-end LR  lowest stable LR in the grid
  middle LR            grid LR closest to the geometric mean of the two
"""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG = "#fbfaf8"; INK = "#222222"; MUTED = "#555555"
ICL_C, IWL_C, CTX_C = "#2a78d6", "#eb6834", "#1baf7b"
OPT_C = {"adamw": "#2a78d6", "muon": "#eb6834", "sgd": "#1baf7b"}
NAMES = {"adamw": "AdamW", "muon": "Muon", "sgd": "SGD+momentum"}
OPTS = ["adamw", "muon", "sgd"]
ROLES = ["peak-ICL LR", "middle LR", "memorization-end LR"]
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "font.size": 11, "axes.titlesize": 12.5, "axes.titlelocation": "left",
    "axes.titlecolor": INK, "legend.frameon": False,
})


def load(d):
    rows = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    return dict(cfg=json.load(open(os.path.join(d, "config.json"))),
                evals=[r for r in rows if r["kind"] == "eval"],
                done=any(r["kind"] == "done" for r in rows), diverged=any(r["kind"] == "diverged" for r in rows))


def grid_runs(pb):
    sweep = "runs/sweep" if pb == 0.5 else "runs/sweep_pb1.0"
    out = {}
    for d in glob.glob(f"{sweep}/*") + glob.glob(f"runs/final_pb{pb}/*"):
        r = load(d)
        if r["done"] and not r["diverged"] and r["cfg"]["steps"] == 100000:
            out.setdefault((r["cfg"]["opt"], r["cfg"]["lr"]), []).append(r)
    return {k: v for k, v in out.items() if len(v) >= 3}


def band(runs, key, k=5):
    n = min(len(r["evals"]) for r in runs)
    x = np.array([e["step"] for e in runs[0]["evals"][:n]], float)
    Y = np.stack([[e[key] for e in r["evals"][:n]] for r in runs])
    if k > 1:
        Y = np.stack([np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, "valid") for y in Y])
    keep = x > 0
    return x[keep], Y.mean(0)[keep], Y.min(0)[keep], Y.max(0)[keep]


def draw(ax, runs, key, color, label=None, endlabel=None, k=5):
    x, m, lo, hi = band(runs, key, k)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, color=color, lw=2.2, label=label)
    if endlabel:
        ax.annotate(f"{endlabel} {m[-1]:.2f}", (x[-1], m[-1]), xytext=(-4, 7), textcoords="offset points",
                    ha="right", va="bottom", fontsize=10, color=INK)


def roles(g):
    out = {}
    for opt in OPTS:
        lrs = sorted(lr for o, lr in g if o == opt)
        peak = max(lrs, key=lambda lr: np.mean([max(e["icl/acc2way"] for e in r["evals"]) for r in g[(opt, lr)]]))
        low = lrs[0]
        if low == peak:
            low = lrs[0] if len(lrs) == 1 else lrs[0]
        mid_target = np.sqrt(peak * low)
        cands = [lr for lr in lrs if lr not in (peak, low)] or [low]
        mid = min(cands, key=lambda lr: abs(np.log(lr) - np.log(mid_target)))
        out[opt] = dict(zip(ROLES, [peak, mid, low]))
    return out


def setup(ax, ylo=0.0, chance=0.5):
    ax.set_xscale("log"); ax.set_xlim(900, 1.15e5 if ax.get_xlim()[1] < 2e5 else ax.get_xlim()[1])
    ax.set_ylim(ylo - 0.01, 1.01)
    ax.axhline(chance, color="#444444", ls=(0, (1, 1.5)), lw=1)


def fig_icl_iwl(pb, g, R):
    fig, axes = plt.subplots(3, 3, figsize=(19.5, 15), sharex=True, sharey=True)
    for i, opt in enumerate(OPTS):
        for j, role in enumerate(ROLES):
            ax = axes[i, j]; lr = R[opt][role]; runs = g[(opt, lr)]
            draw(ax, runs, "icl/acc2way", ICL_C, "ICL", "ICL")
            draw(ax, runs, "iwl/acc", IWL_C, "IWL", "IWL")
            setup(ax)
            ax.set_title(f"{NAMES[opt]} · {role} ({lr:g})")
            if j == 0: ax.set_ylabel("accuracy")
            if i == 2: ax.set_xlabel("training step (log)")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(f"ICL vs IWL over training · {pb:.0%} bursty · mean of 3 seeds, band = min–max "
                 "(ICL chance 0.5, IWL chance ≈0)", x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(f"figs/style_icl_iwl_pb{pb}.png", dpi=110); plt.close(fig)


def fig_by_optimizer(G, RR):
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.5), sharex=True, sharey=True)
    for i, pb in enumerate((1.0, 0.5)):
        for j, role in enumerate(ROLES):
            ax = axes[i, j]
            for opt in OPTS:
                lr = RR[pb][opt][role]
                draw(ax, G[pb][(opt, lr)], "icl/acc2way", OPT_C[opt], f"{NAMES[opt]} {lr:g}")
            setup(ax, ylo=0.4)
            ax.set_title(f"{role}  ·  {pb:.0%} bursty")
            ax.legend(loc="lower right" if pb == 1.0 else "upper right", fontsize=10.5)
            if j == 0: ax.set_ylabel("ICL accuracy (chance 0.5)")
            if i == 1: ax.set_xlabel("training step (log)")
    fig.suptitle("In-context learning by optimizer and learning-rate role (mean of 3 seeds, band = min–max)",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig("figs/style_icl_by_optimizer.png", dpi=110); plt.close(fig)


def fig_long():
    groups = {}
    for d in glob.glob("runs/long/pb1.0_*"):
        r = load(d); groups.setdefault((r["cfg"]["opt"], r["cfg"]["lr"]), []).append(r)
    best = {opt: max((k for k in groups if k[0] == opt), key=lambda k: len(groups[k])) for opt in OPTS}
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6), sharey=True)
    for ax, opt in zip(axes, OPTS):
        runs = groups[best[opt]]
        draw(ax, runs, "icl/acc2way", ICL_C, "ICL, held-out classes", "ICL", k=9)
        draw(ax, runs, "override/acc2way", CTX_C, "follows swapped context", "context", k=9)
        draw(ax, runs, "iwl/acc", IWL_C, "IWL", "IWL", k=9)
        ax.set_xscale("log"); ax.set_xlim(900, 1.1e6); ax.set_ylim(-0.01, 1.01)
        ax.axhline(0.5, color="#444444", ls=(0, (1, 1.5)), lw=1)
        ax.set_title(f"{NAMES[opt]} · lr {best[opt][1]:g} · {len(runs)} seeds")
        ax.set_xlabel("training step (log)")
    axes[0].set_ylabel("accuracy"); axes[0].legend(loc="lower left", fontsize=10.5)
    fig.suptitle("Long training to 1M steps · 100% bursty · best LR per optimizer, mean of 3 seeds, band = min–max",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("figs/style_long_pb1.0.png", dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6), sharey=True)
    for ax, (key, title) in zip(axes, [("icl/acc2way", "ICL accuracy, held-out classes"),
                                       ("override/acc2way", "Follows swapped context labels"),
                                       ("iwl/acc", "IWL accuracy")]):
        for opt in OPTS:
            draw(ax, groups[best[opt]], key, OPT_C[opt], f"{NAMES[opt]} {best[opt][1]:g}", k=9)
        ax.set_xscale("log"); ax.set_xlim(900, 1.1e6); ax.set_ylim(-0.01, 1.01)
        if key != "iwl/acc": ax.axhline(0.5, color="#444444", ls=(0, (1, 1.5)), lw=1)
        ax.set_title(title); ax.set_xlabel("training step (log)")
    axes[0].set_ylabel("accuracy"); axes[1].legend(loc="lower left", fontsize=10.5)
    fig.suptitle("Context reliance fades with long training · 100% bursty · mean of 3 seeds, band = min–max",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("figs/style_long_by_optimizer.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    G = {pb: grid_runs(pb) for pb in (1.0, 0.5)}
    RR = {pb: roles(G[pb]) for pb in G}
    for pb in G:
        print(pb, {o: {k: f"{v:g}" for k, v in r.items()} for o, r in RR[pb].items()})
        fig_icl_iwl(pb, G[pb], RR[pb])
    fig_by_optimizer(G, RR)
    fig_long()
