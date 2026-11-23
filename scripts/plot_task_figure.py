"""Draw the task figure for the paper: Omniglot examples and one bursty / one non-bursty training sequence.

Usage: uv run python scripts/plot_task_figure.py [--out paper/figs/fig0_task.png]
Needs data/omniglot/images.npy and index.json (created by scripts/setup.sh).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "omniglot"

MATCH = "#d95f02"  # border colour for the query's class
INK = "#333333"


def load():
    images = np.load(DATA / "images.npy", mmap_mode="r")
    records = json.load(open(DATA / "index.json"))["records"]
    alphabet = {}
    for r in records:
        alphabet[r["global_class_id"]] = r["alphabet"]
    return images, alphabet


def pick_characters(images, alphabet, n):
    """One clearly drawn character from each of n different alphabets, spread out.

    Within an alphabet we take the character with the most ink (median over its 20 drawings), so the examples are not dots or single lines.
    """
    by_alpha = {}
    for cid in sorted(alphabet):
        by_alpha.setdefault(alphabet[cid], []).append(cid)
    names = list(by_alpha)
    step = max(1, len(names) // n)
    out = []
    for name in names[::step][:n]:
        out.append(max(by_alpha[name], key=lambda c: float(np.median((np.asarray(images[c]) < 128).sum(axis=(1, 2))))))
    return out


def show(ax, img, border=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(border or "#bbbbbb")
        s.set_linewidth(2.5 if border else 0.8)


def label_box(fig, ax_ref, text):
    """Draw a label token to the right of an image axis."""
    bb = ax_ref.get_position()
    w = bb.width * 0.55
    ax = fig.add_axes([bb.x1 + bb.width * 0.08, bb.y0 + bb.height * 0.25, w, bb.height * 0.5])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#f2f2f2", ec="#999999", lw=0.8, transform=ax.transAxes))
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=9, color=INK, transform=ax.transAxes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "paper" / "figs" / "fig0_task.png"))
    args = p.parse_args()
    images, alphabet = load()

    fig = plt.figure(figsize=(7.0, 3.6), dpi=300)

    # (a) Omniglot: 6 characters from different alphabets, 3 drawings each (different people).
    chars = pick_characters(images, alphabet, 6)
    fig.text(0.02, 0.99, "(a) Omniglot: characters from different alphabets, each drawn by different people",
             fontsize=9, color=INK, va="top")
    x0, size, gap = 0.06, 0.068, 0.012
    for j, cid in enumerate(chars):
        for i in range(2):
            ax = fig.add_axes([x0 + j * (2 * size + gap * 2.2) + i * (size + gap * 0.4), 0.74, size, size * 7.0 / 3.6])
            show(ax, images[cid, i * 7])

    # (b) Training sequences [x1, y1, x2, y2, xq].
    fig.text(0.02, 0.66, "(b) Training sequences: two (image, label) pairs, then a query image",
             fontsize=9, color=INK, va="top")
    a, b, c = chars[0], chars[3], chars[5]
    lab = {a: "17", b: "402", c: "88"}
    rows = [
        ("Bursty", 0.335, [(a, 0, True), (b, 0, False)], (a, 5),
         "answer 17: copy from context (ICL)\nor recall from memory (IWL)"),
        ("Non-bursty", 0.04, [(b, 3, False), (c, 0, False)], (a, 5),
         "answer 17: not in context,\nonly memory works (IWL)"),
    ]
    size = 0.085
    h = size * 7.0 / 3.6
    for name, y, ctx, (qc, qd), note in rows:
        fig.text(0.02, y + h / 2, name, fontsize=9, color=INK, va="center", weight="bold")
        x = 0.16
        for cid, d, match in ctx:
            ax = fig.add_axes([x, y, size, h])
            show(ax, images[cid, d], MATCH if match else None)
            label_box(fig, ax, lab[cid])
            x += size * 1.85
        ax = fig.add_axes([x + 0.01, y, size, h])
        show(ax, images[qc, qd], MATCH)
        fig.text(x + 0.01 + size / 2, y - 0.012, "query", ha="center", va="top", fontsize=8, color=INK)
        fig.text(x + size + 0.03, y + h / 2, "→  ?", fontsize=11, color=INK, va="center")
        fig.text(x + size + 0.10, y + h / 2, note, fontsize=8, color=INK, va="center")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
