"""Figures for the circuit analysis (scripts/circuit_analysis.py output).

    python scripts/plot_circuit.py results/drawer50/circuit --out results/drawer50/figs

C1  Where each strategy lives: accuracy under ablations, over training, for the attention-LR sweep at control LR 3e-4.
C2  The conflict inside the network: on flip_val, margin (context label minus memorized label) split into
    context-read parts and self/direct parts, over training, for the full attention x control grid.
C3  Gradient signal: attention-group gradient norm from bursty sequences and the bursty training loss, over
    training, across the grid. Shows the window in which the attention path can still learn.
C4  Attention patterns: layer-2 query -> matching label weight and entropy, attention weight norm.
C5  Rescue at fixed attention LR 1e-4: the same quantities as C2/C3 across control LRs.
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
LR_COLORS = {3e-5: "#9aa5b1", 1e-4: "#2a78d6", 3e-4: "#1baf7b", 1e-3: "#eb6834", 3e-3: "#8e44ad"}


def load_all(root):
    runs = defaultdict(list)  # (attn_lr, control_lr) -> list of per-seed row lists
    for f in sorted(glob.glob(os.path.join(root, "attn*", "seed*", "circuit.jsonl"))):
        rows = [json.loads(l) for l in open(f)]
        if rows:
            runs[(rows[0]["attn_lr"], rows[0]["control_lr"])].append(rows)
    return runs


def series(rows_list, fn):
    """Mean and min/max over seeds of fn(row), aligned on step."""
    steps = [r["step"] for r in rows_list[0]]
    n = min(len(r) for r in rows_list)
    Y = np.array([[fn(r) for r in rows[:n]] for rows in rows_list])
    x = np.array(steps[:n], float)
    keep = x > 0
    return x[keep], Y.mean(0)[keep], Y.min(0)[keep], Y.max(0)[keep]


def band(ax, rows_list, fn, color, label=None, ls="-", lw=1.8):
    x, m, lo, hi = series(rows_list, fn)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(x, m, ls, color=color, lw=lw, label=label)
    return x, m


def logx(ax):
    ax.set_xscale("log"); ax.set_xlim(900, 7e5); ax.set_xlabel("training step (log)")


def fig_c1(runs, out):
    cells = [(a, 3e-4) for a in (1e-4, 3e-4, 1e-3, 3e-3) if (a, 3e-4) in runs]
    panels = [("icl_heldout", "acc", "ICL, held-out alphabets (2-way)", 0.5),
              ("iwl_val", "acc", "IWL, held-out drawings", None),
              ("iwl_train", "acc", "IWL, training drawings", None),
              ("flip_val", "mem", "Flip: answers memorized label", None)]
    variants = [("full", "full model", INK, "-"), ("ctx_mean_ablated", "context reading removed", "#eb6834", "-"),
                ("self_mean_ablated", "self-attention removed", "#1baf7b", "--"), ("direct_only", "direct path only", "#2a78d6", ":")]
    fig, axes = plt.subplots(len(cells), 4, figsize=(19, 3.6 * len(cells)), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i, cell in enumerate(cells):
        for j, (bank, kind, title, chance) in enumerate(panels):
            ax = axes[i, j]
            for v, lab, c, ls in variants:
                band(ax, runs[cell], lambda r: r["banks"][bank][f"{kind}_{v}"], c, lab if (i == 0 and j == 0) else None, ls)
            if chance:
                ax.axhline(chance, color="#444", ls=(0, (1, 1.5)), lw=1)
            ax.set_title(f"attn LR {cell[0]:g} · {title}")
            logx(ax); ax.set_ylim(-0.02, 1.02)
    axes[0, 0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Where each strategy lives: ablations at the query position (control LR 3e-4, mean of seeds, band = min–max)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{out}/C1_ablations_attention_sweep.png", dpi=110); plt.close(fig)


def margin_parts(r, bank):
    b = r["banks"][bank]
    ctx = b["margin_attn1_ctx"] + b["margin_attn2_ctx"]
    own = b["margin_direct"] + b["margin_pos"] + b["margin_attn1_self"] + b["margin_attn2_self"] + b["margin_const"]
    return ctx, own


def fig_c2(runs, out, bank="flip_val", name="C2_margin_decomposition_grid.png",
           title="Inside the conflict: logit margin (context label minus memorized label) by path, flip_val"):
    attn_lrs = sorted({k[0] for k in runs}); ctrl_lrs = sorted({k[1] for k in runs})
    fig, axes = plt.subplots(len(attn_lrs), len(ctrl_lrs), figsize=(4.6 * len(ctrl_lrs), 3.4 * len(attn_lrs)), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i, a in enumerate(attn_lrs):
        for j, c in enumerate(ctrl_lrs):
            ax = axes[i, j]
            if (a, c) in runs:
                band(ax, runs[(a, c)], lambda r: margin_parts(r, bank)[0], "#1baf7b", "read from context" if (i, j) == (0, 0) else None)
                band(ax, runs[(a, c)], lambda r: margin_parts(r, bank)[1], "#eb6834", "query's own path (direct + self-attention)" if (i, j) == (0, 0) else None)
                band(ax, runs[(a, c)], lambda r: sum(margin_parts(r, bank)), INK, "total margin" if (i, j) == (0, 0) else None, lw=1.2)
            ax.axhline(0, color="#444", lw=0.8)
            ax.set_title(f"attn {a:g} · ctrl {c:g} · ratio {a / c:g}")
            logx(ax)
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    axes[0, 0].set_ylabel("margin (logits)")
    fig.suptitle(title + " (mean of seeds, band = min–max)", x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{out}/{name}", dpi=110); plt.close(fig)


def fig_c3(runs, out):
    attn_lrs = sorted({k[0] for k in runs}); ctrl_lrs = sorted({k[1] for k in runs})
    fig, axes = plt.subplots(len(attn_lrs), len(ctrl_lrs), figsize=(4.6 * len(ctrl_lrs), 3.4 * len(attn_lrs)), sharex=True)
    axes = np.atleast_2d(axes)
    for i, a in enumerate(attn_lrs):
        for j, c in enumerate(ctrl_lrs):
            ax = axes[i, j]
            if (a, c) in runs:
                band(ax, runs[(a, c)], lambda r: r["gradients"]["gradnorm_attention_bursty"], "#2a78d6", "attention grad norm (bursty seqs)" if (i, j) == (0, 0) else None)
                band(ax, runs[(a, c)], lambda r: r["gradients"]["gradnorm_control_bursty"], "#9aa5b1", "control grad norm (bursty seqs)" if (i, j) == (0, 0) else None, "--")
                ax2 = ax.twinx(); ax2.grid(False); ax2.set_ylim(-0.02, 1.02); ax2.spines["right"].set_visible(True)
                band(ax2, runs[(a, c)], lambda r: r["banks"]["icl_heldout"]["acc_full"], "#1baf7b", "ICL accuracy (right axis)" if (i, j) == (0, 0) else None)
                band(ax2, runs[(a, c)], lambda r: r["gradients"]["acc_bursty"], "#eb6834", "accuracy on bursty training seqs (right axis)" if (i, j) == (0, 0) else None, ":")
                if (i, j) == (0, 0):
                    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
                    ax.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8)
            ax.set_title(f"attn {a:g} · ctrl {c:g} · ratio {a / c:g}")
            logx(ax); ax.set_yscale("log")
    axes[0, 0].set_ylabel("gradient norm")
    fig.suptitle("Gradient signal to the attention path, and when the bursty task gets solved (mean of seeds)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{out}/C3_gradient_signal_grid.png", dpi=110); plt.close(fig)


def fig_c4(runs, out):
    cells = [(a, 3e-4) for a in (1e-4, 3e-4, 1e-3, 3e-3) if (a, 3e-4) in runs]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    for cell in cells:
        c = LR_COLORS[cell[0]]
        band(axes[0], runs[cell], lambda r: r["banks"]["icl_heldout"]["attn2_match_label"], c, f"attn LR {cell[0]:g}")
        band(axes[1], runs[cell], lambda r: r["banks"]["icl_heldout"]["attn2_entropy"], c)
        band(axes[2], runs[cell], lambda r: r["banks"]["icl_heldout"]["attn1_label_to_own_image"], c)
        band(axes[3], runs[cell], lambda r: r["group_norms"]["attention"], c)
    axes[0].set_title("Layer 2: query → matching label (mean over heads)"); axes[0].set_ylim(0, 1)
    axes[1].set_title("Layer 2: attention entropy at the query (nats)"); axes[1].axhline(np.log(5), color="#444", ls=(0, (1, 1.5)), lw=1)
    axes[2].set_title("Layer 1: label token → its own image"); axes[2].set_ylim(0, 1)
    axes[3].set_title("Attention weight norm (all q/k/v/o)"); axes[3].set_yscale("log")
    for ax in axes:
        logx(ax)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Attention patterns on held-out ICL episodes, control LR 3e-4 (mean of seeds, band = min–max)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{out}/C4_attention_patterns.png", dpi=110); plt.close(fig)


def fig_c5(runs, out):
    cells = [(1e-4, c) for c in (3e-5, 1e-4, 3e-4, 1e-3) if (1e-4, c) in runs]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    for cell in cells:
        c = LR_COLORS[cell[1]]
        band(axes[0], runs[cell], lambda r: r["banks"]["icl_heldout"]["acc_full"], c, f"control LR {cell[1]:g}")
        band(axes[1], runs[cell], lambda r: r["gradients"]["acc_bursty"], c)
        band(axes[2], runs[cell], lambda r: r["gradients"]["gradnorm_attention_bursty"], c)
        band(axes[3], runs[cell], lambda r: margin_parts(r, "flip_val")[0], c)
        band(axes[3], runs[cell], lambda r: margin_parts(r, "flip_val")[1], c, ls=":")
    axes[0].set_title("ICL accuracy, held-out alphabets"); axes[0].set_ylim(0.4, 1); axes[0].axhline(0.5, color="#444", ls=(0, (1, 1.5)), lw=1)
    axes[1].set_title("Accuracy on bursty training sequences"); axes[1].set_ylim(0, 1)
    axes[2].set_title("Attention gradient norm (bursty seqs)"); axes[2].set_yscale("log")
    axes[3].set_title("Flip margin: context read (solid) vs own path (dotted)"); axes[3].axhline(0, color="#444", lw=0.8)
    for ax in axes:
        logx(ax)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("The rescue, mechanistically: attention LR fixed at 1e-4, control LR varied (mean of seeds)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{out}/C5_rescue_mechanism.png", dpi=110); plt.close(fig)


def fig_c6(runs, out):
    """Each run: when the bursty training task got solved (attention loses its signal) vs peak ICL and ICL onset."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    seen = set()
    for (a, c), rl in sorted(runs.items()):
        for rows in rl:
            steps = np.array([r["step"] for r in rows]); accb = np.array([r["gradients"]["acc_bursty"] for r in rows])
            icl = np.array([r["banks"]["icl_heldout"]["acc_full"] for r in rows])
            solved = steps[np.argmax(accb > 0.9)] if (accb > 0.9).any() else np.nan
            onset = steps[np.argmax(icl > 0.6)] if (icl > 0.6).any() else np.nan
            col = LR_COLORS[a]; lab = f"attn LR {a:g}" if a not in seen else None; seen.add(a)
            axes[0].scatter(solved, icl.max(), color=col, s=40 + 25 * np.log10(c / 3e-5), alpha=0.8, label=lab)
            axes[1].scatter(solved, onset, color=col, s=40 + 25 * np.log10(c / 3e-5), alpha=0.8)
    axes[0].set_xscale("log"); axes[0].set_xlabel("step when bursty training accuracy passes 0.9 (set by control LR)")
    axes[0].set_ylabel("peak ICL accuracy"); axes[0].set_ylim(0.45, 1); axes[0].set_title("ICL forms only if the task is solved late enough")
    lim = (2e3, 1e6); axes[1].plot(lim, lim, color="#444", lw=0.8, ls=(0, (2, 2)))
    axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlim(lim); axes[1].set_ylim(lim)
    axes[1].set_xlabel("step when bursty training accuracy passes 0.9"); axes[1].set_ylabel("step when ICL passes 0.6 (missing if never)")
    axes[1].set_title("ICL onset vs task solved (dot size = control LR)")
    axes[0].legend(fontsize=9)
    fig.suptitle("The race, summarised over the whole grid (one dot per run)", x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(f"{out}/C6_race_summary.png", dpi=110); plt.close(fig)


def table(runs, out):
    lines = ["| attn LR | ctrl LR | ratio | seeds | peak ICL | step bursty acc > 0.9 | attn grad norm at that step | ICL (ctx removed) | IWL val (ctx removed) | IWL val (direct only) | flip: context margin at end | flip: own-path margin at end |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (a, c), rl in sorted(runs.items()):
        n = min(len(r) for r in rl)
        def mean_at(fn, idx=-1):
            return float(np.mean([fn(rows[idx]) for rows in rl]))
        steps = [r["step"] for r in rl[0][:n]]
        peak = float(np.mean([max(r["banks"]["icl_heldout"]["acc_full"] for r in rows[:n]) for rows in rl]))
        acc_b = np.mean([[r["gradients"]["acc_bursty"] for r in rows[:n]] for rows in rl], 0)
        k = int(np.argmax(acc_b > 0.9)) if (acc_b > 0.9).any() else None
        solved = f"{steps[k]:,}" if k is not None else "never"
        g = f"{mean_at(lambda r: r['gradients']['gradnorm_attention_bursty'], k):.3f}" if k is not None else "-"
        cm, om = (float(np.mean([margin_parts(rows[-1], 'flip_val')[i] for rows in rl])) for i in (0, 1))
        lines.append(f"| {a:g} | {c:g} | {a / c:g} | {len(rl)} | {peak:.3f} | {solved} | {g} | "
                     f"{mean_at(lambda r: r['banks']['icl_heldout']['acc_ctx_mean_ablated']):.3f} | "
                     f"{mean_at(lambda r: r['banks']['iwl_val']['acc_ctx_mean_ablated']):.3f} | "
                     f"{mean_at(lambda r: r['banks']['iwl_val']['acc_direct_only']):.3f} | {cm:+.2f} | {om:+.2f} |")
    open(f"{out}/circuit_summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load_all(a.root)
    print({k: len(v) for k, v in runs.items()})
    fig_c1(runs, a.out); fig_c2(runs, a.out); fig_c3(runs, a.out); fig_c4(runs, a.out); fig_c5(runs, a.out); fig_c6(runs, a.out)
    fig_c2(runs, a.out, bank="icl_heldout", name="C2b_margin_decomposition_icl_heldout.png",
           title="Held-out ICL: logit margin (correct label minus other context label) by path")
    table(runs, a.out)
