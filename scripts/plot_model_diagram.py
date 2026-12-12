"""Model diagram: which parameters are in the attention group and which in the control group.

Writes paper/figs/fig_model.png (and a copy in results/drawer50/figs/).
"""
import os
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, Circle

BG = "#fbfaf8"
ATT = "#2a78d6"      # attention group (eta_att)
CTL = "#eb6834"      # control group (eta_ctl)
FRZ = "#9a9893"      # frozen, not trained
INK = "#1f1f1e"
MUTED = "#6b6a66"
LINE = "#8a8984"

fig, ax = plt.subplots(figsize=(10, 2.9), dpi=200)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 110)
ax.set_ylim(-1, 30)
ax.axis("off")


def box(x, y, w, h, text, color, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                fc=(*to_rgb(color), 0.14), ec=color, lw=1.5, zorder=2))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, text, ha="center", va="center", fontsize=8, color=INK, zorder=3)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.5, color=MUTED, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=INK, zorder=3)


def line(xs, ys, head=True):
    ax.plot(xs, ys, color=LINE, lw=1.0, zorder=1, solid_capstyle="butt")
    if head:
        ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                    arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.0, mutation_scale=8,
                                    shrinkA=0, shrinkB=0), zorder=1)


H = 5.0
YI, YL, YP = 22, 13, 4          # rows: image, label, position
ym = YL + H / 2                  # main line

# --- inputs -----------------------------------------------------------------
for y, t in [(YI, "image"), (YL, "label"), (YP, "position")]:
    ax.text(0.5, y + H / 2, t, ha="left", va="center", fontsize=8, color=INK)
box(9, YI, 14, H, "ResNet18", FRZ, sub="frozen")
box(27, YI, 15, H, "Image projection", CTL, sub="512 → 64")
box(27, YL, 15, H, "Label embedding", CTL, sub="7,712 × 64")
box(27, YP, 15, H, "Position", CTL, sub="embedding")
line([6.2, 9], [YI + H / 2] * 2)
line([23, 27], [YI + H / 2] * 2)
line([6.0, 27], [YL + H / 2] * 2)
line([7.8, 27], [YP + H / 2] * 2)

# merge: the three embeddings form the token sequence
jx = 46
line([42, 44, 44], [YI + H / 2, YI + H / 2, ym], head=False)
line([42, 44, 44], [YP + H / 2, YP + H / 2, ym], head=False)
line([42, jx], [ym, ym], head=False)
ax.text(44.6, YI + H / 2, r"sequence" "\n" r"$x_1\,y_1\,x_2\,y_2\,x_q$", ha="left", va="center",
        fontsize=6.5, color=MUTED)

# --- transformer block x2 ---------------------------------------------------
bx, by, bw, bh = 48, 6.5, 30, 16.5
ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=1.2",
                            fc="none", ec=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=0))
ax.text(bx + bw - 0.8, by + bh - 0.9, "× 2 layers", ha="right", va="top", fontsize=7, color=MUTED)
box(bx + 3, YL, 9, H, "Layer", CTL, sub="norm")
box(bx + 14.5, YL, 11, H, "Attention", ATT, sub="Q, K, V, O")
px = bx + bw - 1.8                       # residual add
line([jx, bx + 3], [ym, ym])
line([bx + 12, bx + 14.5], [ym, ym])
line([bx + 25.5, px - 1.0], [ym, ym])
ax.add_patch(Circle((px, ym), 1.0, fc=BG, ec=LINE, lw=1.0, zorder=2))
ax.text(px, ym, "+", ha="center", va="center", fontsize=8, color=MUTED, zorder=3)
# residual path underneath
line([bx + 1.5, bx + 1.5, px, px], [ym, by + 2.0, by + 2.0, ym - 1.0])
ax.text((bx + px) / 2, by + 2.0, "residual", ha="center", va="bottom", fontsize=6.5, color=MUTED)

# --- output -----------------------------------------------------------------
box(81, YL, 9, H, "Layer", CTL, sub="norm (final)")
box(93, YL, 11, H, "Readout", CTL, sub="64 → 7,712")
line([px + 1.0, 81], [ym, ym])
line([90, 93], [ym, ym])
line([104, 106.5], [ym, ym])
ax.text(106.8, ym, "label", ha="left", va="center", fontsize=8, color=INK)

# --- legend -----------------------------------------------------------------
items = [(ATT, r"attention group, $\eta_{\mathrm{att}}$ (3% of weights)"),
         (CTL, r"control group, $\eta_{\mathrm{ctl}}$ (97%; label embedding + readout alone 93%)"),
         (FRZ, "frozen")]
lx = [9, 41, 92]
for x, (c, lab) in zip(lx, items):
    ax.add_patch(FancyBboxPatch((x, -0.6), 2.0, 2.0, boxstyle="round,pad=0,rounding_size=0.4",
                                fc=(*to_rgb(c), 0.14), ec=c, lw=1.3))
    ax.text(x + 2.8, 0.4, lab, ha="left", va="center", fontsize=7, color=INK)

out = ["paper/figs/fig_model.png", "results/drawer50/figs/fig_model.png"]
for o in out:
    os.makedirs(os.path.dirname(o), exist_ok=True)
    fig.savefig(o, bbox_inches="tight", facecolor=BG)
print("wrote", out)
