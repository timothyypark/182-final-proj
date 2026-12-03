"""Freeze-timing figure: how final ICL depends on when control params are frozen.

    python scripts/plot_freeze_timing.py \
        --freeze results/drawer50/freeze_runs \
        --baselines results/drawer50/runs \
        --circuit results/drawer50/circuit/attn0.0001_ctrl0.0003 \
        --out results/drawer50/figs
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BG = "#fbfaf8"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "font.size": 10.5, "axes.titlesize": 11.5, "axes.titlelocation": "left",
    "axes.titlecolor": INK, "legend.frameon": False,
})

BURSTY_CROSS_STEP = 15_868
FREEZE_STEPS = [6_250, 9_375, 12_500, 18_750, 25_000, 50_000]
ATTN_LR = 1e-4
CTRL_LR = 3e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--baselines", required=True)
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    conds = {}
    for cfg_path in glob.glob(os.path.join(a.freeze, "**", "config.json"), recursive=True):
        cfg = json.load(open(cfg_path))
        if "training" not in cfg:
            continue
        fz = cfg["training"].get("freeze")
        if not fz:
            continue
        if not (np.isclose(cfg["optimizer"]["lr"], ATTN_LR) and
                np.isclose(cfg["optimizer"]["control"]["lr"], CTRL_LR) and
                fz["group"] == "control"):
            continue
        v = os.path.join(os.path.dirname(cfg_path), "validation.jsonl")
        if os.path.exists(v):
            conds.setdefault(fz["at_step"], []).append((cfg["seeds"]["initialization"], v))

    baselines = {}
    local_base = {}
    for cfg_path in glob.glob(os.path.join(a.baselines, "**", "config.json"), recursive=True):
        cfg = json.load(open(cfg_path))
        if "training" not in cfg:
            continue
        if cfg["training"].get("freeze"):
            continue
        if np.isclose(cfg["optimizer"]["lr"], ATTN_LR) and np.isclose(cfg["optimizer"]["control"]["lr"], CTRL_LR):
            v = os.path.join(os.path.dirname(cfg_path), "validation.jsonl")
            if os.path.exists(v):
                baselines[cfg["seeds"]["initialization"]] = v
    for cfg_path in glob.glob(os.path.join(a.freeze, "**", "config.json"), recursive=True):
        cfg = json.load(open(cfg_path))
        if "training" not in cfg:
            continue
        if cfg["training"].get("freeze"):
            continue
        if np.isclose(cfg["optimizer"]["lr"], ATTN_LR) and np.isclose(cfg["optimizer"]["control"]["lr"], CTRL_LR):
            v = os.path.join(os.path.dirname(cfg_path), "validation.jsonl")
            if os.path.exists(v):
                local_base[cfg["seeds"]["initialization"]] = v
    for s, v in local_base.items():
        baselines.setdefault(s, v)

    circuit_data = {}
    for seed_dir in sorted(glob.glob(os.path.join(a.circuit, "seed*"))):
        seed = int(os.path.basename(seed_dir).replace("seed", ""))
        circuit_data[seed] = [json.loads(l) for l in open(os.path.join(seed_dir, "circuit.jsonl"))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # --- Left panel: ICL at end vs freeze step ---
    freeze_x = sorted(conds)
    icl_by_step = {}
    short_run_note = False
    for at in freeze_x:
        icl_vals = []
        for seed, v in sorted(conds[at]):
            recs = [json.loads(l) for l in open(v)]
            icl = recs[-1]["metrics"]["icl_heldout"]["restricted_accuracy"]
            last_step = recs[-1]["step"]
            if last_step < 600_000:
                short_run_note = True
            icl_vals.append(icl)
            print(f"  freeze@{at:>6,}  seed {seed}  ICL={icl:.4f}  (step {last_step:,})")
        icl_by_step[at] = icl_vals

    means = [np.mean(icl_by_step[at]) for at in freeze_x]
    ax1.fill_between(freeze_x, [min(icl_by_step[at]) for at in freeze_x], [max(icl_by_step[at]) for at in freeze_x],
                     color=BLUE, alpha=0.15, lw=0, zorder=1, label="frozen (min-max over seeds)")
    ax1.plot(freeze_x, means, "o-", color=BLUE, markersize=8, linewidth=1.8, zorder=3, label="frozen (mean)")

    baseline_icl = []
    for seed in sorted(baselines):
        recs = [json.loads(l) for l in open(baselines[seed])]
        baseline_icl.append(recs[-1]["metrics"]["icl_heldout"]["restricted_accuracy"])
        print(f"  unfrozen baseline  seed {seed}  ICL={baseline_icl[-1]:.4f}")
    ax1.axhline(np.mean(baseline_icl), color=MUTED, linestyle="--", linewidth=1.5, label="no freeze (mean)", zorder=1)
    ax1.axhspan(min(baseline_icl), max(baseline_icl), color=MUTED, alpha=0.1, zorder=0)

    ax1.set_ylim(0.45, 1.0)
    ax1.axvline(BURSTY_CROSS_STEP, color=INK, linestyle=":", linewidth=1.4, zorder=1)
    ax1.text(BURSTY_CROSS_STEP * 1.06, 0.985, "bursty training\naccuracy passes 0.9", fontsize=8.5, color=INK, va="top")

    ax1.set_xscale("log")
    ax1.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e3:.1f}k".replace(".0k", "k")))
    ax1.set_xlabel("freeze step (log scale)", fontsize=10, color=INK)
    ax1.set_ylabel("held-out ICL at end of training", fontsize=10, color=INK)
    ax1.set_title("ICL at the end of training vs. when control is frozen", fontsize=11, color=INK)
    ax1.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.8))

    # --- Right panel: bursty accuracy + attention gradnorm vs step ---
    ax2b = ax2.twinx()
    per_seed = []
    for seed in sorted(circuit_data):
        recs = circuit_data[seed]
        per_seed.append({r["step"]: r["gradients"] for r in recs if 0 < r["step"] <= 62_500})
    steps = sorted(set.intersection(*[set(d) for d in per_seed]))
    for ax, key, colour, label in ((ax2, "acc_bursty", AQUA, "bursty training accuracy"),
                                   (ax2b, "gradnorm_attention_bursty", ORANGE, "attention grad norm (bursty)")):
        stack = np.array([[d[s][key] for s in steps] for d in per_seed])
        ax.fill_between(steps, stack.min(0), stack.max(0), color=colour, alpha=0.18, lw=0)
        ax.plot(steps, stack.mean(0), color=colour, linewidth=1.8, label=label)

    for at in FREEZE_STEPS:
        ax2.axvline(at, color=MUTED, linewidth=0.7, linestyle="--", alpha=0.4)
        ax2.text(at, 1.03, f"{at/1e3:.2f}".rstrip("0").rstrip(".") + "k", fontsize=7, color=MUTED,
                 ha="center", va="bottom", rotation=90)
    ax2.axvline(BURSTY_CROSS_STEP, color=INK, linestyle=":", linewidth=1.4)

    ax2.axhline(0.9, color=AQUA, linewidth=0.6, linestyle=":", alpha=0.4)

    ax2.set_xscale("log")
    ax2.set_xlabel("training step (log scale)", fontsize=10, color=INK)
    ax2.set_ylabel("bursty training accuracy", fontsize=10, color=AQUA)
    ax2b.set_ylabel("attention gradient norm (bursty)", fontsize=10, color=ORANGE)
    ax2.set_ylim(-0.02, 1.08)
    ax2.set_title("Memorization of bursty sequences (seeds 0–1: mean, band = min–max)", fontsize=11, color=INK, pad=28)
    ax2.tick_params(axis="y", colors=AQUA)
    ax2b.tick_params(axis="y", colors=ORANGE)
    ax2b.spines["right"].set_visible(True)
    ax2b.spines["right"].set_color(ORANGE)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "C9_freeze_timing.png"), dpi=150)
    plt.close(fig)
    print(f"wrote {a.out}/C9_freeze_timing.png")


if __name__ == "__main__":
    main()
