import json, glob, collections
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "results/singh_aug8/runs"; OUT = "results/singh_aug8/figs"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C4 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "lines.linewidth": 2})
runs = collections.defaultdict(dict)
for f in glob.glob(f"{ROOT}/singh_bursty*/gpt_2l_64d/*/seed_*/*/validation.jsonl"):
    d = f.rsplit("/", 1)[0]; cfg = json.load(open(d + "/config.json"))
    recs = sorted((json.loads(l) for l in open(f)), key=lambda r: r["step"])
    if recs[-1]["step"] < 625000: continue
    exp = f.split("/")[3]; seed = int(f.split("/")[6].split("_")[1])
    s = np.array([r["step"] for r in recs])
    m = {k: np.array([r["metrics"][k][a] for r in recs]) for k, a in
         [("icl_singh", "restricted_accuracy"), ("ciwl", "restricted_accuracy"), ("iwl", "full_accuracy"), ("flip", "restricted_accuracy")]}
    runs[(exp, cfg["optimizer"]["name"], cfg["optimizer"]["lr"])][seed] = (s, m)
PEAK = {("singh_bursty100", "adamw"): 1e-3, ("singh_bursty100", "muon"): 1e-3, ("singh_bursty100", "sgd_momentum"): 1e-2,
        ("singh_bursty50", "adamw"): 1e-3, ("singh_bursty50", "muon"): 3e-3, ("singh_bursty50", "sgd_momentum"): 1e-2}
ROLES = {"singh_bursty100": {"adamw": [1e-3, 1e-4, 3e-5], "muon": [1e-3, 3e-4, 1e-4], "sgd_momentum": [1e-2, None, 3e-3]},
         "singh_bursty50": {"adamw": [1e-3, 1e-4, 3e-6], "muon": [3e-3, 3e-4, 1e-4], "sgd_momentum": [1e-2, 3e-3, 1e-3]}}
OPT = {"adamw": "AdamW", "muon": "Muon", "sgd_momentum": "SGD+momentum"}
EXP = {"singh_bursty100": "100% bursty", "singh_bursty50": "50% bursty"}
def agg(key, metric):
    seeds = {k: v for k, v in runs[key].items() if k != 100}
    s = next(iter(seeds.values()))[0]; Y = np.stack([v[1][metric] for v in seeds.values()])
    keep = s > 0; return s[keep], Y[:, keep]
def band(ax, s, Y, c, label=None):
    ax.fill_between(s, Y.min(0), Y.max(0), color=c, alpha=.18, lw=0)
    ax.plot(s, Y.mean(0), color=c, label=label)
def fmt(ax):
    ax.set_xscale("log"); ax.set_ylim(-.02, 1.02); ax.set_xlim(3000, 7e5)

# Fig 1: Singh-style strategy curves per optimizer at peak-ICL LR
MET = [("icl_singh", "ICL"), ("ciwl", "CIWL"), ("iwl", "IWL"), ("flip", "Flip")]
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
for r, exp in enumerate(EXP):
    for c, opt in enumerate(OPT):
        ax = axes[r, c]; lr = PEAK[(exp, opt)]
        for (k, name), col in zip(MET, C4):
            s, Y = agg((exp, opt, lr), k); band(ax, s, Y, col, name)
        fmt(ax); ax.set_title(f"{OPT[opt]}, lr {lr:g}  ·  {EXP[exp]}", color=INK, fontsize=10.5, loc="left")
        if c == 0: ax.set_ylabel("accuracy")
        if r == 1: ax.set_xlabel("training step (log)")
axes[0, 0].legend(frameon=False, loc="center left", fontsize=9)
for ax in axes.flat: ax.axhline(.5, color=INK2, lw=.8, ls=":")
fig.suptitle("Which strategy the model uses over training (peak-ICL LR, mean of 3 seeds, band = min–max)", color=INK, x=.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/1_strategies_per_optimizer.png", dpi=150)

# Fig 2: ICL head-to-head per role
OC = dict(zip(OPT, C4[:3]))
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
for r, exp in enumerate(EXP):
    for c, role in enumerate(["peak-ICL LR", "middle LR", "memorization-end LR"]):
        ax = axes[r, c]
        for opt in OPT:
            lr = ROLES[exp][opt][c]
            if lr is None: continue
            s, Y = agg((exp, opt, lr), "icl_singh"); band(ax, s, Y, OC[opt], f"{OPT[opt]} {lr:g}")
        fmt(ax); ax.set_ylim(.4, 1.0); ax.axhline(.5, color=INK2, lw=.8, ls=":")
        ax.set_title(f"{role}  ·  {EXP[exp]}", color=INK, fontsize=10.5, loc="left")
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        if c == 0: ax.set_ylabel("ICL accuracy (chance 0.5)")
        if r == 1: ax.set_xlabel("training step (log)")
fig.suptitle("In-context learning rises then fades — by optimizer (mean of 3 seeds, band = min–max)", color=INK, x=.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/2_icl_by_optimizer_and_role.png", dpi=150)

# Fig 3: individual seeds, ICL, peak-ICL LR
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, exp in zip(axes, EXP):
    for opt in OPT:
        key = (exp, opt, PEAK[(exp, opt)])
        for i, (sd, (s, m)) in enumerate(sorted((k, v) for k, v in runs[key].items() if k != 100)):
            ax.plot(s[s > 0], m["icl_singh"][s > 0], color=OC[opt], lw=1.3, label=OPT[opt] if i == 0 else None)
    fmt(ax); ax.set_ylim(.4, 1.0); ax.axhline(.5, color=INK2, lw=.8, ls=":")
    ax.set_title(f"Each seed separately · {EXP[exp]} · peak-ICL LR", color=INK, fontsize=10.5, loc="left")
    ax.set_xlabel("training step (log)"); ax.legend(frameon=False, fontsize=9)
axes[0].set_ylabel("ICL accuracy")
fig.tight_layout(); fig.savefig(f"{OUT}/3_icl_seeds.png", dpi=150)
print("ok")
