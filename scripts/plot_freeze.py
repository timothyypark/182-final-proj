"""Freeze interventions vs their unfrozen baselines.

    python scripts/plot_freeze.py --runs results/drawer50/freeze_runs --baselines results/drawer50/runs --out results/drawer50/figs

Finds every run under --runs whose config has training.freeze, pairs it with the baseline run (no freeze) with the
same attention LR, control LR and seed, taken from --baselines (Hugging Face release, seeds 0 and 1) or, failing that,
from an unfrozen run under --runs, and plots ICL (held-out alphabets), IWL (held-out drawings) and the flip
memorized-label rate over training.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG = "#fbfaf8"; INK = "#222222"; MUTED = "#555555"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "font.size": 10.5, "axes.titlesize": 11.5, "axes.titlelocation": "left",
    "axes.titlecolor": INK, "legend.frameon": False,
})
METRICS = [("icl_heldout", "restricted_accuracy", "ICL, held-out alphabets (2-way)", 0.5),
           ("iwl_val", "full_accuracy", "IWL, held-out drawings", None),
           ("flip_val", "memorized_accuracy", "Flip: answers memorized label", None),
           ("flip_val", "restricted_accuracy", "Flip: follows context label", 0.5)]
PLOT_METRICS = [METRICS[0], METRICS[1], METRICS[3]]


def curve(path, bank, key):
    rows = [json.loads(l) for l in open(path)]
    return np.array([r["step"] for r in rows]), np.array([r["metrics"][bank][key] for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--baselines", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", choices=["original", "timing", "all"], default="original")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    conds = defaultdict(list)  # (attn, ctrl, group, at) -> [(seed, validation path)]
    local_base = {}  # (attn, ctrl, seed) -> validation path of an unfrozen local run
    # --baselines may be the HF layout (attn*/seed*/validation.jsonl) or a runs dir (…/config.json); scan both.
    cfg_paths = glob.glob(os.path.join(a.runs, "**", "config.json"), recursive=True)
    cfg_paths += [p for p in glob.glob(os.path.join(a.baselines, "**", "config.json"), recursive=True)
                  if p not in cfg_paths]
    for cfg_path in cfg_paths:
        cfg = json.load(open(cfg_path))
        if "training" not in cfg:
            continue  # HF config.json files describe the model, not a run
        fz = cfg["training"].get("freeze")
        v = os.path.join(os.path.dirname(cfg_path), "validation.jsonl")
        if not fz:
            if os.path.exists(v):
                local_base[(cfg["optimizer"]["lr"], cfg["optimizer"]["control"]["lr"], cfg["seeds"]["initialization"])] = v
            continue
        if os.path.exists(v):
            conds[(cfg["optimizer"]["lr"], cfg["optimizer"]["control"]["lr"], fz["group"], fz["at_step"])].append(
                (cfg["seeds"]["initialization"], v))
    keys = sorted(conds)
    ORIGINAL = {(0.0001, 0.0003, "control", 6250), (0.0001, 0.0003, "control", 50000),
                (0.001, 0.0003, "control", 12500), (0.001, 0.0003, "treatment", 12500)}
    TIMING = {(0.0001, 0.0003, "control", 9375), (0.0001, 0.0003, "control", 12500),
              (0.0001, 0.0003, "control", 18750), (0.0001, 0.0003, "control", 25000)}
    if a.conditions == "original":
        fig_keys = [k for k in keys if k in ORIGINAL]
    elif a.conditions == "timing":
        fig_keys = [k for k in keys if k in TIMING]
    else:
        fig_keys = keys

    def _plot_rows(plot_keys):
        ncols = len(PLOT_METRICS)
        fig, axes = plt.subplots(len(plot_keys), ncols,
                                 figsize=(5 * ncols, 3.5 * len(plot_keys)), sharex=True)
        axes = np.atleast_2d(axes)

        cond_info = []
        for k in plot_keys:
            attn, ctrl, group, at = k
            seeds_data = sorted(conds[k])
            base_paths = []
            last_steps = []
            for seed, v in seeds_data:
                base = os.path.join(a.baselines, f"attn{attn:g}_ctrl{ctrl:g}",
                                    f"seed{seed}", "validation.jsonl")
                if not os.path.exists(base):
                    base = local_base[(attn, ctrl, seed)]
                base_paths.append(base)
                xf, _ = curve(v, PLOT_METRICS[0][0], PLOT_METRICS[0][1])
                xb, _ = curve(base, PLOT_METRICS[0][0], PLOT_METRICS[0][1])
                last_steps.extend([xf[-1], xb[-1]])
            cond_info.append((seeds_data, base_paths, min(last_steps)))

        global_trunc = max(ci[2] for ci in cond_info)

        for i, (k, (seeds_data, base_paths, trunc)) in enumerate(
                zip(plot_keys, cond_info)):
            attn, ctrl, group, at = k
            for j, (bank, key, title, chance) in enumerate(PLOT_METRICS):
                ax = axes[i, j]
                f_arrs, b_arrs = [], []
                common_steps = None

                for (seed, v), base in zip(seeds_data, base_paths):
                    xf, yf = curve(v, bank, key)
                    xb, yb = curve(base, bank, key)
                    mf, mb = xf <= trunc, xb <= trunc
                    if common_steps is None:
                        common_steps = xf[mf]
                    n = len(common_steps)
                    f_arrs.append(yf[mf][:n])
                    b_arrs.append(yb[mb][:n])

                n = min(len(common_steps),
                        *(len(arr) for arr in f_arrs + b_arrs))
                common_steps = common_steps[:n]
                f_stack = np.array([arr[:n] for arr in f_arrs])
                b_stack = np.array([arr[:n] for arr in b_arrs])

                ax.fill_between(common_steps, b_stack.min(0), b_stack.max(0),
                                color="#9aa5b1", alpha=0.15)
                ax.plot(common_steps, b_stack.mean(0), color="#9aa5b1", lw=1.6,
                        label="baseline (no freeze)" if j == 0 else None)

                fc = "#eb6834" if group == "control" else "#2a78d6"
                ax.fill_between(common_steps, f_stack.min(0), f_stack.max(0),
                                color=fc, alpha=0.15)
                ax.plot(common_steps, f_stack.mean(0), color=fc, lw=1.8,
                        label=f"{group} frozen at {at:,}" if j == 0 else None)

                ax.axvline(at, color="#444", lw=0.8, ls=(0, (2, 2)))
                if chance:
                    ax.axhline(chance, color="#444", ls=(0, (1, 1.5)), lw=1)
                ax.set_xscale("log")
                ax.set_xlim(900, global_trunc * 1.1)
                ax.set_ylim(-0.02, 1.02)
                ax.set_title(f"attn {attn:g} · ctrl {ctrl:g} · {title}")
                if i == len(plot_keys) - 1:
                    ax.set_xlabel("training step (log scale)")
                if j == 0:
                    ax.legend(loc="upper left", fontsize=8.5)
        fig.suptitle("Causal test: freezing one parameter group mid-training\n"
                     "(mean over 5 seeds, shaded = min–max; "
                     "curves end at the last step all seeds reached)",
                     x=0.01, ha="left", fontsize=14, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        return fig

    fig = _plot_rows(fig_keys)
    fig.savefig(f"{a.out}/C7_freeze_interventions.png", dpi=110)

    lines = ["| attn LR | ctrl LR | frozen | at step | seeds | min steps compared | ICL peak (frozen / baseline) | ICL at end (frozen / baseline) | IWL val at end (frozen / baseline) | flip memorized at end (frozen / baseline) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        attn, ctrl, group, at = k
        stats = defaultdict(list)
        for n_idx, (seed, v) in enumerate(sorted(conds[k])):
            base = os.path.join(a.baselines, f"attn{attn:g}_ctrl{ctrl:g}", f"seed{seed}", "validation.jsonl")
            if not os.path.exists(base):
                base = local_base[(attn, ctrl, seed)]
            for j, (bank, key, title, chance) in enumerate(METRICS):
                xb, yb = curve(base, bank, key); xf, yf = curve(v, bank, key)
                n = min(len(yf), len(yb))
                if j == 0:
                    stats["steps"].append(xf[n - 1]); stats["peak_f"].append(yf[:n].max()); stats["peak_b"].append(yb[:n].max())
                    stats["end_f"].append(yf[n - 1]); stats["end_b"].append(yb[n - 1])
                if j == 1:
                    stats["iwl_f"].append(yf[n - 1]); stats["iwl_b"].append(yb[n - 1])
                if j == 2:
                    stats["mem_f"].append(yf[n - 1]); stats["mem_b"].append(yb[n - 1])
        f = lambda s: (f"{np.mean(stats[s + '_f']):.2f} ± {np.std(stats[s + '_f'], ddof=1):.2f} / "
                       f"{np.mean(stats[s + '_b']):.2f} ± {np.std(stats[s + '_b'], ddof=1):.2f}")
        lines.append(f"| {attn:g} | {ctrl:g} | {group} | {at:,} | {len(conds[k])} | {int(min(stats['steps'])):,} | "
                     f"{f('peak')} | {f('end')} | {f('iwl')} | {f('mem')} |")
    open(f"{a.out}/freeze_summary.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
