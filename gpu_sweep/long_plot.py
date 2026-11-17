"""Long-run (1M step) curves: mean over seeds with min-max band, per optimizer/LR.

  python long_plot.py --out figs/long
"""
import argparse, glob, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"adamw": "#2a78d6", "sgd": "#eb6834", "muon": "#1baf7b"}
NAMES = {"adamw": "AdamW", "sgd": "SGD+momentum", "muon": "Muon"}
PANELS = [("icl/acc2way", "ICL accuracy (held-out classes, 2-way)"),
          ("override/acc2way", "Context override: follows context"),
          ("override/follows_weights", "Context override: answers memorised label"),
          ("iwl/acc", "IWL accuracy"), ("loss", "Training loss"), ("bursty/acc", "Bursty training accuracy")]
MARKS = (100_000, 250_000, 500_000, 750_000, 1_000_000)

p = argparse.ArgumentParser(); p.add_argument("--out", required=True); a = p.parse_args()
groups = {}
for d in sorted(glob.glob("runs/long/*")):
    cfg = json.load(open(f"{d}/config.json"))
    rows = [json.loads(l) for l in open(f"{d}/log.jsonl")]
    key = (cfg["p_bursty"], cfg["opt"], cfg["lr"])
    groups.setdefault(key, []).append((os.path.basename(d), rows))

def series(rows, key):
    if key == "loss":
        t = [r for r in rows if r["kind"] == "train"]
        x = np.array([r["step"] for r in t]); y = np.array([r["loss"] for r in t]); k = 20
        return x[k - 1:], np.convolve(y, np.ones(k) / k, mode="valid")
    e = [r for r in rows if r["kind"] == "eval"]
    x = np.array([r["step"] for r in e]); y = np.array([r[key] for r in e]); k = 5
    return x[k - 1:], np.convolve(y, np.ones(k) / k, mode="valid")

lines = ["| bursty | optimizer | lr | seeds | metric | " + " | ".join(f"{m // 1000}k" for m in MARKS) + " |",
         "|---|---|---|---|---|" + "---|" * len(MARKS)]
for pb in sorted({k[0] for k in groups}):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    styles = {}
    for (gpb, opt, lr), runs in sorted(groups.items()):
        if gpb != pb:
            continue
        styles.setdefault(opt, iter(["-", "--", ":"]))
        ls = next(styles[opt])
        for ax, (key, title) in zip(axes.flat, PANELS):
            xs, ys = zip(*[series(r, key) for _, r in runs])
            n = min(len(x) for x in xs); x = xs[0][:n]; Y = np.stack([y[:n] for y in ys])
            ax.plot(x, Y.mean(0), ls, color=COLORS[opt], lw=1.6, label=f"{NAMES[opt]} lr {lr:g} ({len(runs)} seed{'s' * (len(runs) > 1)})")
            if len(runs) > 1:
                ax.fill_between(x, Y.min(0), Y.max(0), color=COLORS[opt], alpha=0.15, lw=0)
            ax.set_title(title, fontsize=11); ax.grid(alpha=0.25); ax.set_xlabel("step")
            ax.set_xscale("log")
            if key == "loss": ax.set_yscale("log")
            else: ax.set_ylim(-0.02, 1.02)
        for key, name in (("icl/acc2way", "ICL"), ("override/acc2way", "follows context"), ("iwl/acc", "IWL")):
            vals = []
            for m in MARKS:
                v = [np.mean([r[key] for r in rows if r["kind"] == "eval" and m - 5000 < r["step"] <= m]) for _, rows in runs]
                vals.append(f"{np.mean(v):.2f}")
            lines.append(f"| {pb:.0%} | {NAMES[opt]} | {lr:g} | {len(runs)} | {name} | " + " | ".join(vals) + " |")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{pb:.0%} bursty training, out to 1M steps (shaded: min to max over seeds)")
    fig.tight_layout(); fig.savefig(f"{a.out}_pb{pb}.png", dpi=110); plt.close(fig)
open(f"{a.out}_summary.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
