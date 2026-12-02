"""Select best learning rates from a sweep, and summarise final multi-seed runs.

  python summarize.py select runs/sweep_pb0.5 --pb 0.5 --jobs_prefix jobs/seeds_pb0.5
  python summarize.py final  runs/sweep_pb0.5 runs/final_pb0.5 --out figs/final_pb0.5

Best LR per optimizer = lowest mean training loss over the last 5k steps among
runs that finished without diverging. This criterion does not look at ICL/IWL
metrics, so tuning is not biased toward either strategy.
"""
import argparse
import glob
import json
import os

import numpy as np

OPTS = ["adamw", "sgd", "muon"]
COLORS = {"adamw": "#2a78d6", "sgd": "#eb6834", "muon": "#1baf7b"}
NAMES = {"adamw": "AdamW", "sgd": "SGD+momentum", "muon": "Muon"}


def load(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    rows = [json.loads(l) for l in open(os.path.join(run, "log.jsonl"))]
    kinds = {r["kind"] for r in rows}
    return dict(cfg=cfg, run=run, train=[r for r in rows if r["kind"] == "train"],
                evals=[r for r in rows if r["kind"] == "eval"],
                done="done" in kinds, diverged="diverged" in kinds)


def final_loss(r, window=5000):
    last = r["train"][-1]["step"]
    return float(np.mean([t["loss"] for t in r["train"] if t["step"] > last - window]))


def sweep_table(sweep_dir):
    runs = [load(d) for d in sorted(glob.glob(os.path.join(sweep_dir, "*")))
            if os.path.exists(os.path.join(d, "log.jsonl"))]
    best = {}
    lines = ["| optimizer | lr | status | final train loss | final ICL (2-way) | peak ICL (2-way) | final IWL |",
             "|---|---|---|---|---|---|---|"]
    for opt in OPTS:
        cands = sorted([r for r in runs if r["cfg"]["opt"] == opt], key=lambda r: r["cfg"]["lr"])
        ok = [r for r in cands if r["done"] and not r["diverged"]]
        if ok:
            best[opt] = min(ok, key=final_loss)
        for r in cands:
            status = "diverged" if r["diverged"] else "done" if r["done"] else "incomplete"
            e = r["evals"]
            mark = " **(best)**" if best.get(opt) is r else ""
            lines.append(f"| {NAMES[opt]} | {r['cfg']['lr']:g}{mark} | {status} | "
                         f"{final_loss(r):.3f} | {e[-1]['icl/acc2way']:.3f} | "
                         f"{max(x['icl/acc2way'] for x in e):.3f} | {e[-1]['iwl/acc']:.3f} |")
        if opt in best:
            lrs = [r["cfg"]["lr"] for r in cands]
            if best[opt]["cfg"]["lr"] in (min(lrs), max(lrs)):
                lines.append(f"| | | note: best {NAMES[opt]} LR is at the edge of the grid | | | | |")
    return best, "\n".join(lines)


def cmd_select(a):
    best, table = sweep_table(a.sweep)
    print(table)
    jobs = []
    for opt, r in best.items():
        lr = r["cfg"]["lr"]
        for s in a.seeds:
            jobs.append(f"{opt}_lr{lr:g}_s{s} --opt {opt} --lr {lr:g} --p_bursty {a.pb} --seed {s} --data_seed {s}")
    for i in range(a.n_files):
        with open(f"{a.jobs_prefix}_{i}.txt", "w") as f:
            f.write("\n".join(jobs[i::a.n_files]) + "\n")
    print(f"wrote {len(jobs)} seed jobs to {a.jobs_prefix}_[0..{a.n_files - 1}].txt")


def cmd_final(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best, table = sweep_table(a.sweep)
    groups = {}
    for opt, r in best.items():
        seeds = [r] + [load(d) for d in sorted(glob.glob(os.path.join(a.final, f"{opt}_lr{r['cfg']['lr']:g}_s*")))
                       if os.path.exists(os.path.join(d, "log.jsonl"))]
        groups[opt] = [s for s in seeds if s["evals"]]

    panels = [("loss", "Training loss"), ("icl/acc2way", "ICL accuracy (held-out classes, 2-way)"),
              ("iwl/acc", "IWL accuracy"), ("override/acc2way", "Context override: follows context"),
              ("override/follows_weights", "Context override: answers memorised label"),
              ("bursty/acc", "Bursty training-distribution accuracy")]
    for xmode in ("step", "loss"):
        fig, axes = plt.subplots(2, 3, figsize=(17, 9))
        for opt, seeds in groups.items():
            for ax, (key, title) in zip(axes.flat, panels):
                for i, s in enumerate(seeds):
                    ts = np.array([t["step"] for t in s["train"]])
                    tl = np.array([t["loss"] for t in s["train"]])
                    es = np.array([e["step"] for e in s["evals"]])
                    if key == "loss":
                        k = 10
                        x, y = ts[k - 1:], np.convolve(tl, np.ones(k) / k, mode="valid")
                    else:
                        y = np.array([e[key] for e in s["evals"]])
                        idx = np.searchsorted(ts, es, side="right")
                        x = es if xmode == "step" else np.array([tl[max(0, j - 5):max(1, j)].mean() for j in idx])
                    ax.plot(x, y, color=COLORS[opt], lw=1.3, alpha=0.85,
                            label=f"{NAMES[opt]} (lr {s['cfg']['lr']:g}, {len(seeds)} seeds)" if i == 0 else None)
                ax.set_title(title, fontsize=11)
                ax.grid(alpha=0.25)
                if key == "loss":
                    ax.set_xlabel("step"); ax.set_yscale("log")
                else:
                    ax.set_ylim(-0.02, 1.02)
                    ax.set_xlabel("step" if xmode == "step" else "training loss (log, decreasing)")
                    if xmode == "loss":
                        ax.set_xscale("log")
                        if not ax.xaxis_inverted():
                            ax.invert_xaxis()
        axes[0, 0].legend(fontsize=9)
        fig.suptitle(a.title)
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        fig.savefig(f"{a.out}_vs_{xmode}.png", dpi=110)
        plt.close(fig)

    lines = [f"## {a.title}", "", "### Learning-rate sweep (seed 0)", "", table, "",
             "### Best LR per optimizer, across seeds (mean, min to max)", "",
             "| optimizer | lr | seeds | final train loss | peak ICL | step of peak ICL | final ICL | final IWL | final override (follows context) |",
             "|---|---|---|---|---|---|---|---|---|"]

    def fmt(v):
        return f"{np.mean(v):.3f} ({np.min(v):.3f} to {np.max(v):.3f})"

    for opt, seeds in groups.items():
        icl = [np.array([e["icl/acc2way"] for e in s["evals"]]) for s in seeds]
        peak_step = [int(s["evals"][int(np.argmax(c))]["step"]) for s, c in zip(seeds, icl)]
        lines.append(f"| {NAMES[opt]} | {seeds[0]['cfg']['lr']:g} | {len(seeds)} | {fmt([final_loss(s) for s in seeds])} | "
                     f"{fmt([c.max() for c in icl])} | {', '.join(map(str, peak_step))} | {fmt([c[-1] for c in icl])} | "
                     f"{fmt([s['evals'][-1]['iwl/acc'] for s in seeds])} | "
                     f"{fmt([s['evals'][-1]['override/acc2way'] for s in seeds])} |")
    open(f"{a.out}_summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("sweep"); s.add_argument("--pb", required=True); s.add_argument("--jobs_prefix", required=True)
    s.add_argument("--seeds", type=int, nargs="+", default=[1, 2]); s.add_argument("--n_files", type=int, default=3)
    f = sub.add_parser("final")
    f.add_argument("sweep"); f.add_argument("final"); f.add_argument("--out", required=True); f.add_argument("--title", default="")
    a = p.parse_args()
    cmd_select(a) if a.cmd == "select" else cmd_final(a)
