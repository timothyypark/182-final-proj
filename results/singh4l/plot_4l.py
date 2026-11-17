import json, glob, collections
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C4 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "lines.linewidth": 2})
MET = [("icl_singh", "restricted_accuracy"), ("ciwl", "restricted_accuracy"), ("iwl", "full_accuracy"), ("flip", "restricted_accuracy")]
def load(pattern):
    runs = collections.defaultdict(dict)
    for f in glob.glob(pattern):
        d = f.rsplit("/", 1)[0]; cfg = json.load(open(d + "/config.json"))
        recs = sorted((json.loads(l) for l in open(f)), key=lambda r: r["step"])
        if recs[-1]["step"] < 625000: continue
        seed = cfg["seeds"]["initialization"]
        if seed == 100: continue
        s = np.array([r["step"] for r in recs])
        runs[(cfg["training"]["p_bursty"], cfg["optimizer"]["name"], cfg["optimizer"]["lr"])][seed] = (s, {k: np.array([r["metrics"][k][a] for r in recs]) for k, a in MET})
    return runs
R4 = load("results/singh4l/runs/*/gpt_4l_64d/*/seed_*/*/validation.jsonl")
R2 = load("results/singh_aug8/runs/*/gpt_2l_64d/*/seed_*/*/validation.jsonl")
PEAK = {(1.0, "adamw"): 1e-3, (1.0, "muon"): 1e-3, (1.0, "sgd_momentum"): 1e-2, (0.5, "adamw"): 1e-3, (0.5, "muon"): 3e-3, (0.5, "sgd_momentum"): 1e-2}
OPT = {"adamw": "AdamW", "muon": "Muon", "sgd_momentum": "SGD+momentum"}
PB = {1.0: "100% bursty", 0.5: "50% bursty"}
def agg(runs, key, m):
    v = list(runs[key].values()); s = v[0][0]; Y = np.stack([x[1][m] for x in v]); k = s > 0
    return s[k], Y[:, k]
def band(ax, s, Y, c, label=None, ls="-"):
    ax.fill_between(s, Y.min(0), Y.max(0), color=c, alpha=.16, lw=0); ax.plot(s, Y.mean(0), color=c, label=label, ls=ls)
def fmt(ax, lo=-.02):
    ax.set_xscale("log"); ax.set_ylim(lo, 1.02); ax.set_xlim(3000, 7e5); ax.axhline(.5, color=INK2, lw=.8, ls=":")
# Fig A: 4-layer strategy curves (ICL, IWL, CIWL, Flip)
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
for r, pb in enumerate(PB):
    for c, opt in enumerate(OPT):
        ax = axes[r, c]; lr = PEAK[(pb, opt)]
        for (k, _), name, col in zip(MET, ["ICL", "CIWL", "IWL", "Flip"], C4):
            s, Y = agg(R4, (pb, opt, lr), k); band(ax, s, Y, col, name)
            if k == "flip" or (k == "iwl" and pb == 1.0): continue
            ax.annotate(f"{name} {Y.mean(0)[-1]:.2f}", (s[-1], Y.mean(0)[-1]), xytext=(-4, -12 if k == "ciwl" else 5),
                        textcoords="offset points", ha="right", fontsize=8.5, color=INK)
        fmt(ax); ax.set_title(f"{OPT[opt]}, lr {lr:g} · {PB[pb]}", color=INK, fontsize=10.5, loc="left")
        if c == 0: ax.set_ylabel("accuracy")
        if r == 1: ax.set_xlabel("training step (log)")
axes[0, 0].legend(frameon=False, loc="center left", fontsize=9)
fig.suptitle("4-layer model: ICL / CIWL / IWL / Flip over training (peak-ICL LR from 2-layer, mean of 3 seeds, band = min–max)", color=INK, x=.01, ha="left")
fig.tight_layout(); fig.savefig("results/singh4l/figs/1_strategies_4layer.png", dpi=150)
# Fig B: 2-layer vs 4-layer ICL and IWL per optimizer
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
for r, pb in enumerate(PB):
    for c, opt in enumerate(OPT):
        ax = axes[r, c]; key = (pb, opt, PEAK[(pb, opt)])
        for runs, depth, ls in [(R2, "2 layers", "--"), (R4, "4 layers", "-")]:
            s, Y = agg(runs, key, "icl_singh"); band(ax, s, Y, C4[0], f"ICL, {depth}", ls)
            if pb == 0.5:
                s, Y = agg(runs, key, "iwl"); band(ax, s, Y, C4[1], f"IWL, {depth}", ls)
            else:
                s, Y = agg(runs, key, "ciwl"); band(ax, s, Y, C4[2], f"CIWL, {depth}", ls)
        fmt(ax); ax.set_title(f"{OPT[opt]}, lr {key[2]:g} · {PB[pb]}", color=INK, fontsize=10.5, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="lower left" if pb == 1.0 else "upper right")
        if c == 0: ax.set_ylabel("accuracy")
        if r == 1: ax.set_xlabel("training step (log)")
fig.suptitle("2-layer (dashed) vs 4-layer (solid), same LR · mean of 3 seeds, band = min–max", color=INK, x=.01, ha="left")
fig.tight_layout(); fig.savefig("results/singh4l/figs/2_depth_comparison.png", dpi=150)
# Fig C: per-seed ICL
OC = dict(zip(OPT, C4[:3]))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, pb in zip(axes, PB):
    for opt in OPT:
        for i, (sd, (s, m)) in enumerate(sorted(R4[(pb, opt, PEAK[(pb, opt)])].items())):
            ax.plot(s[s > 0], m["icl_singh"][s > 0], color=OC[opt], lw=1.3, label=OPT[opt] if i == 0 else None)
    fmt(ax, .4); ax.set_title(f"4 layers · each seed · {PB[pb]}", color=INK, fontsize=10.5, loc="left")
    ax.set_xlabel("training step (log)"); ax.legend(frameon=False, fontsize=9)
axes[0].set_ylabel("ICL accuracy")
fig.tight_layout(); fig.savefig("results/singh4l/figs/3_icl_seeds_4layer.png", dpi=150)
print("ok")
