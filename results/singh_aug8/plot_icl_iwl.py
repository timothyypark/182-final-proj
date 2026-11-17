import sys; sys.argv = ["x"]
exec(open("results/singh_aug8/plot_figs.py").read().split("# Fig 1")[0])
ROLE_NAMES = ["peak-ICL LR", "middle LR", "memorization-end LR"]
for exp in ["singh_bursty50", "singh_bursty100"]:
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True, sharey=True)
    for r, opt in enumerate(OPT):
        for c, role in enumerate(ROLE_NAMES):
            ax = axes[r, c]; lr = ROLES[exp][opt][c]
            fmt(ax); ax.axhline(.5, color=INK2, lw=.8, ls=":")
            if lr is None:
                ax.text(.5, .5, "no middle LR\n(only 2 roles for SGD here)", transform=ax.transAxes, ha="center", va="center", color=INK2)
                ax.set_title(f"{OPT[opt]} · {role}", color=INK, fontsize=10.5, loc="left"); continue
            for k, name, col in [("icl_singh", "ICL", C4[0]), ("iwl", "IWL", C4[1]), ("ciwl", "CIWL", C4[2])]:
                s, Y = agg((exp, opt, lr), k); band(ax, s, Y, col, name)
                ax.annotate(f"{name} {Y.mean(0)[-1]:.2f}", (s[-1], Y.mean(0)[-1]), xytext=(-4, -12 if k == "ciwl" else 6), textcoords="offset points",
                            ha="right", fontsize=8.5, color=INK)
            ax.set_title(f"{OPT[opt]} · {role} ({lr:g})", color=INK, fontsize=10.5, loc="left")
            if c == 0: ax.set_ylabel("accuracy")
            if r == 2: ax.set_xlabel("training step (log)")
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(f"ICL vs IWL vs CIWL over training · {EXP[exp]} · mean of 3 seeds, band = min–max (ICL & CIWL chance 0.5, IWL chance ≈0)",
                 color=INK, x=.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/4_icl_vs_iwl_{exp.split('_')[1]}.png", dpi=150)
print("ok")
