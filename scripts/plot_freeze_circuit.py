"""Circuit measurements of the freeze-intervention models vs their unfrozen baselines.

    python scripts/plot_freeze_circuit.py --freeze results/drawer50/circuit_freeze --grid results/drawer50/circuit \
        --out results/drawer50/figs

--freeze holds circuit_analysis.py output for the exported freeze runs (folders attn{A}_ctrl{C}_{tag}/seed{S}, where tag
is freeze-<group>@<step> or baseline). Baselines for seeds 0-1 come from --grid (the released grid runs), for seeds 2-4
from the *_baseline folders. Seeds 2-4 stopped at 400k-425k steps, so curves after that are the mean of seeds 0-1 and the
summary table compares everything at step 400,000.
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG = "#fbfaf8"; INK = "#222222"; MUTED = "#555555"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "font.size": 10.5, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.titlecolor": INK, "legend.frameon": False,
})
GREY = "#9aa5b1"; COLOR = {"control": "#eb6834", "attention": "#2a78d6"}
CMP_STEP = 400_000


def load(path):
    return [json.loads(l) for l in open(path)]


def own(b):
    return b["margin_direct"] + b["margin_pos"] + b["margin_attn1_self"] + b["margin_attn2_self"]


def ctx(b):
    return b["margin_attn1_ctx"] + b["margin_attn2_ctx"]


PANELS = [
    ("ICL held-out: full model", lambda r: r["banks"]["icl_heldout"]["acc_full"], 0.5, False),
    ("ICL held-out: context reading removed", lambda r: r["banks"]["icl_heldout"]["acc_ctx_mean_ablated"], 0.5, False),
    ("Layer 2: query → matching label", lambda r: r["banks"]["icl_heldout"]["attn2_match_label"], None, False),
    ("Attention grad norm (bursty seqs)", lambda r: r["gradients"]["gradnorm_attention_bursty"], None, True),
    ("IWL held-out drawings", lambda r: r["banks"]["iwl_val"]["acc_full"], None, False),
    ("Flip margin: context read (+ = follow context)", lambda r: ctx(r["banks"]["flip_val"]), 0.0, False),
    ("Flip margin: own path (− = memorized label)", lambda r: own(r["banks"]["flip_val"]), 0.0, False),
]


def band(ax, runs, fn, color, label, lw=1.8):
    by = defaultdict(list)
    for rows in runs:
        for r in rows:
            by[r["step"]].append(fn(r))
    xs = np.array(sorted(s for s in by if s > 0))
    m = np.array([np.mean(by[s]) for s in xs]); lo = np.array([np.min(by[s]) for s in xs]); hi = np.array([np.max(by[s]) for s in xs])
    ax.plot(xs, m, color=color, lw=lw, label=label)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)


def at(rows, step, fn):
    r = min(rows, key=lambda r: abs(r["step"] - step))
    return fn(r) if abs(r["step"] - step) <= 0.05 * step else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True); ap.add_argument("--grid", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fr, grid = Path(a.freeze), Path(a.grid)
    conds = defaultdict(list); base = defaultdict(list)
    for p in sorted(fr.glob("attn*/seed*/circuit.jsonl")):
        m = re.match(r"attn([\d.e-]+)_ctrl([\d.e-]+)_(.+)", p.parent.parent.name)
        attn, ctrl, tag = float(m.group(1)), float(m.group(2)), m.group(3)
        if tag == "baseline":
            base[(attn, ctrl)].append(load(p))
        else:
            g, s = re.match(r"freeze-(\w+)@(\d+)", tag).groups()
            conds[(attn, ctrl, g, int(s))].append(load(p))
    for (attn, ctrl) in {(k[0], k[1]) for k in conds}:
        for s in (0, 1):
            p = grid / f"attn{attn:g}_ctrl{ctrl:g}" / f"seed{s}" / "circuit.jsonl"
            if p.exists():
                base[(attn, ctrl)].append(load(p))
    keys = sorted(conds, key=lambda k: (-k[0], k[2], k[3]))
    fig, axes = plt.subplots(len(keys), len(PANELS), figsize=(3.6 * len(PANELS), 2.9 * len(keys)), sharex=True)
    axes = np.atleast_2d(axes)
    head = ["| condition | seeds (frozen / base) |"] + [f" {t} |" for t, *_ in PANELS]
    lines = ["".join(head), "|" + "---|" * (len(PANELS) + 2)]
    for i, k in enumerate(keys):
        attn, ctrl, g, s = k
        row = [f"| attn {attn:g}, ctrl {ctrl:g}, {g} frozen at {s:,} | {len(conds[k])} / {len(base[(attn, ctrl)])} |"]
        for j, (title, fn, ref, logy) in enumerate(PANELS):
            ax = axes[i, j]
            band(ax, base[(attn, ctrl)], fn, GREY, "baseline (no freeze)")
            band(ax, conds[k], fn, COLOR[g], f"{g} frozen at {s:,}")
            ax.axvline(s, color="#444", lw=0.8, ls=(0, (2, 2)))
            if ref is not None:
                ax.axhline(ref, color="#444", ls=(0, (1, 1.5)), lw=1)
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_title(title if i == 0 else title, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"attn {attn:g} · {g}\nfrozen at {s:,}", color=INK)
                ax.legend(loc="upper left", fontsize=8)
            if i == len(keys) - 1:
                ax.set_xlabel("training step (log)")
            fv = [v for v in (at(r, CMP_STEP, fn) for r in conds[k]) if v is not None]
            bv = [v for v in (at(r, CMP_STEP, fn) for r in base[(attn, ctrl)]) if v is not None]
            row.append(f" {np.mean(fv):.2f} / {np.mean(bv):.2f} |")
        lines.append("".join(row))
    fig.suptitle("Inside the frozen models: circuit measurements vs the unfrozen baseline (mean of seeds, band = min–max)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(f"{a.out}/C8_freeze_circuits.png", dpi=110)
    txt = (f"Values at step {CMP_STEP:,} (all seeds reach it), frozen / baseline, mean over seeds.\n\n" + "\n".join(lines) + "\n")
    open(f"{a.out}/freeze_circuit_summary.md", "w").write(txt); print(txt)


if __name__ == "__main__":
    main()
