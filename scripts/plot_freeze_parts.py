"""Freezing parts of the control group (E2): which part has to be frozen for ICL, and where memory goes instead.

Left: held-out ICL at the end of training for each frozen part, one dot per seed, in two settings
(attention LR 1e-4 frozen at 6,250 steps; attention LR 1e-3 frozen at the ICL peak, 12,500 steps).
Right: for the three key conditions (mean over both settings), IWL on training drawings (free recall) and the
share of Flip episodes answered from memory rather than from the context. CIWL is left out: it stays high
(0.9+) in every condition, including when the model uses ICL, so it does not show where memory is stored.

    python scripts/plot_freeze_parts.py --freeze results/drawer50/freeze_runs \
        --baselines results/drawer50/runs --out results/drawer50/figs
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED = "#1f1f1e", "#6b6a66"
BG = "#fbfaf8"
BLUE, ORANGE = "#2a78d6", "#eb6834"                   # the two settings (validated pair)
GREEN, AMBER = "#1baf7a", "#eda100"  # IWL, Flip-from-memory (validated pair; bars carry value labels)
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "font.size": 10.5, "axes.titlesize": 11.5, "axes.titlelocation": "left",
})

CTRL_LR = 3e-4
SETTINGS = [  # (attention LR, freeze step, label, colour)
    (1e-4, 6250, "attention LR $10^{-4}$, frozen at 6,250 (before ICL)", BLUE),
    (1e-3, 12500, "attention LR $10^{-3}$, frozen at 12,500 (ICL peak)", ORANGE),
]
PARTS = [  # (freeze group or None for baseline, x label)
    (None, "nothing\n(baseline)"),
    ("ctl_proj", "image\nprojection"),
    ("ctl_normpos", "LayerNorms\n+ position"),
    ("ctl_labelemb", "label\nembedding"),
    ("ctl_head", "readout"),
    ("ctl_tables", "label emb.\n+ readout"),
    ("control", "all control"),
]
RIGHT = [("ctl_head", "readout\nfrozen"), ("ctl_labelemb", "label emb.\nfrozen"), ("ctl_tables", "both\nfrozen")]
METRICS = [  # (eval, key, label, colour)
    ("iwl_train", "full_accuracy", "IWL, training drawings (free recall)", GREEN),
    ("flip_val", "memorized_accuracy", "Flip: answers from memory", AMBER),
]


def final_metrics(run_dir):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "validation.jsonl"))]
    return rows[-1]["metrics"]


def collect(freeze_root, baseline_root):
    """{(attn_lr, group or None): [metrics of each seed at its last evaluation]}"""
    out = {}
    for cfg_path in glob.glob(os.path.join(freeze_root, "**", "config.json"), recursive=True):
        cfg = json.load(open(cfg_path))
        fz = cfg["training"].get("freeze")
        if not fz or not np.isclose(cfg["optimizer"]["control"]["lr"], CTRL_LR):
            continue
        for attn, step, _, _ in SETTINGS:
            if np.isclose(cfg["optimizer"]["lr"], attn) and fz["at_step"] == step and fz["group"] != "treatment":
                out.setdefault((attn, fz["group"]), []).append(final_metrics(os.path.dirname(cfg_path)))
    for cfg_path in glob.glob(os.path.join(baseline_root, "**", "config.json"), recursive=True):
        cfg = json.load(open(cfg_path))
        if cfg["training"].get("freeze") or not np.isclose(cfg["optimizer"]["control"]["lr"], CTRL_LR):
            continue
        for attn, _, _, _ in SETTINGS:
            if np.isclose(cfg["optimizer"]["lr"], attn):
                out.setdefault((attn, None), []).append(final_metrics(os.path.dirname(cfg_path)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--baselines", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = collect(a.freeze, a.baselines)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})

    # Left: end-of-training ICL per frozen part, dots per seed, short bar at the mean
    x = np.arange(len(PARTS))
    off = {SETTINGS[0][0]: -0.17, SETTINGS[1][0]: 0.17}
    rng = np.random.default_rng(0)
    for attn, step, label, col in SETTINGS:
        for i, (group, _) in enumerate(PARTS):
            vals = [m["icl_heldout"]["restricted_accuracy"] for m in data.get((attn, group), [])]
            if not vals:
                continue
            xs = x[i] + off[attn] + rng.uniform(-0.05, 0.05, len(vals))
            ax1.scatter(xs, vals, s=34, color=col, edgecolor=BG, linewidth=1.2, zorder=3,
                        label=label if i == 0 else None)
            ax1.plot([x[i] + off[attn] - 0.12, x[i] + off[attn] + 0.12], [np.mean(vals)] * 2,
                     color=col, linewidth=2.2, zorder=2)
            print(f"{label[:22]:22s} {str(group):13s} n={len(vals)} mean ICL {np.mean(vals):.3f}")
    ax1.axhline(0.5, color=MUTED, linestyle=":", linewidth=1.2, zorder=1)
    ax1.text(len(PARTS) - 0.55, 0.505, "chance", fontsize=8.5, color=MUTED, va="bottom", ha="right")
    ax1.axvspan(4.5, 6.5, color="#efeee9", zorder=0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[1] for p in PARTS], fontsize=9.5, color=INK)
    ax1.set_ylim(0.45, 1.0)
    ax1.set_xlim(-0.6, len(PARTS) - 0.4)
    ax1.set_ylabel("held-out ICL at step 625,000", fontsize=10, color=INK)
    ax1.text(6, 0.465, "3 of 5 seeds:\nlast eval ~440,000", fontsize=7.5, color=MUTED, ha="center", va="bottom")
    ax1.set_xlabel("frozen part of the control group", fontsize=10, color=INK)
    ax1.set_title("Which part has to be frozen for ICL (dots: seeds; bar: mean)", fontsize=11, color=INK)
    ax1.grid(axis="x", visible=False)
    ax1.legend(fontsize=8.5, loc="upper left", frameon=False)

    # Right: what the model learns instead, at the end of training (mean over both settings' seeds)
    w = 0.34
    xr = np.arange(len(RIGHT))
    for j, (ev, key, label, col) in enumerate(METRICS):
        means = []
        for group, _ in RIGHT:
            vals = [m[ev][key] for attn, _, _, _ in SETTINGS for m in data.get((attn, group), [])]
            means.append(np.mean(vals))
        bars = ax2.bar(xr + (j - 0.5) * w, means, width=w - 0.03, color=col, label=label, zorder=2)
        for b, v in zip(bars, means):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                     fontsize=8, color=INK)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([r[1] for r in RIGHT], fontsize=9.5, color=INK)
    ax2.set_ylim(0, 1.25)
    ax2.set_yticks(np.arange(0, 1.01, 0.2))
    ax2.set_ylabel("accuracy at end of training", fontsize=10, color=INK)
    ax2.set_title("Where the memory goes instead (mean of both settings)", fontsize=11, color=INK)
    ax2.grid(axis="x", visible=False)
    ax2.legend(fontsize=8.5, loc="upper center", frameon=False, ncol=2)

    fig.tight_layout()
    out = os.path.join(a.out, "C10_freeze_parts.png")
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
