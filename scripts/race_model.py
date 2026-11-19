"""Minimal race model of ICL vs IWL learning dynamics, fitted to the drawer50 LR runs.

Usage:
    uv run python scripts/race_model.py            # fit, print summary, write figures
    uv run python scripts/race_model.py --no-fit   # use the stored fitted parameters

Model (one step = one optimizer step, pi = 0.5 = bursty fraction):
    p = w^2 / (1 + w^2)                       IWL accuracy on training drawings
    z = a * u,  q = z^2 / (1 + z^2)           ICL success on bursty sequences
    e_n = 1 - p,  e_b = (1 - p)(1 - q)        error on non-bursty / bursty sequences
    w += eta_c * r_w * (pi e_b + (1 - pi) e_n)          IWL, control LR, noise-dominated (SGD-like)
    u += eta_c * r_u * pi * e_b * (1 - u)               label read-out, control LR, saturates at 1
    g  = pi * e_n * u * dq/dz  -  lam * p * a           drive on the matching attention: benefit - IWL-dependent cost
    a += eta_a * k_a * g                                matching attention, attention LR
Observed:  ICL (held-out, 2-way) = 0.5 + 0.5 q,   IWL (train drawings) = p.
Free parameters: r_w, r_u, lam, k_a, a0. See docs/race-model.md.

Variant (not the fitted model): Adam-normalized attention steps,
    a += eta_a * s_a * g / sqrt(g^2 + sigma^2)
which is plain gradient for |g| << sigma and sign-like (step eta_a * s_a) for |g| >> sigma. A free fit of this
form ran sigma and s_a to infinity together (the plain-gradient limit), so it is kept only for comparison.
"""

import argparse
import glob
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results/drawer50"
FIGS = ROOT / "figs"
PI = 0.5
T_END = 625_000
DT_MAX = 50.0
PEAK_WEIGHT = 30.0
NAMES = ["r_w", "r_u", "lam", "k_a", "a0"]
# Result of the fit below (seed-mean curves + PEAK_WEIGHT x peak ICL, attention LR <= 1e-3).
FITTED = dict(r_w=0.1055, r_u=4.671, lam=1.408, k_a=1.251, a0=0.01918)
# Adam-normalized variant fitted to the curves only, with a0 = 1e-3 and sigma = 0.01 held fixed (sign-like regime).
ADAM_VARIANT = dict(r_w=0.1064, r_u=1.599, lam=1.099, a0=1e-3, sigma=0.01, s_a=0.2854)
ATT = [1e-4, 3e-4, 1e-3, 3e-3]
CTRL = [3e-5, 1e-4, 3e-4, 1e-3]
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


# ---------------------------------------------------------------- data
def load_runs():
    runs = []
    for f in sorted(glob.glob(str(ROOT / "runs/**/validation.jsonl"), recursive=True)):
        f = Path(f)
        cfg = json.loads((f.parent / "config.json").read_text())
        recs = [json.loads(line) for line in open(f) if line.strip()]
        if (f.parent / "step0_validation.json").exists():
            recs = [json.loads((f.parent / "step0_validation.json").read_text()) | {"step": 0}] + recs
        ck = f.parent / "checkpoint_evals.jsonl"
        ckpts = [json.loads(line) for line in open(ck) if line.strip()] if ck.exists() else []

        def arr(rs, ev, key):
            return np.array([r["metrics"][ev][key] for r in rs])

        runs.append(dict(
            att=cfg["optimizer"]["lr"], ctrl=cfg["optimizer"]["control"]["lr"], seed=cfg["seeds"]["initialization"],
            steps=np.array([r["step"] for r in recs]), icl=arr(recs, "icl_heldout", "restricted_accuracy"),
            iwl=arr(recs, "iwl_train", "full_accuracy"), ciwl=arr(recs, "ciwl_val", "restricted_accuracy"),
            ck_steps=np.array([r["step"] for r in ckpts]),
            ck_icl=arr(ckpts, "icl_heldout", "restricted_accuracy") if ckpts else np.array([]),
            ck_iwl=arr(ckpts, "iwl_train", "full_accuracy") if ckpts else np.array([]),
        ))
    return runs


def cells(runs):
    """Seed-mean curves per (attention LR, control LR) cell, on the common validation steps."""
    out = {}
    for key in sorted({(r["att"], r["ctrl"]) for r in runs}):
        rs = [r for r in runs if (r["att"], r["ctrl"]) == key]
        n = min(len(r["steps"]) for r in rs)
        out[key] = dict(steps=rs[0]["steps"][:n], icl=np.mean([r["icl"][:n] for r in rs], 0),
                        iwl=np.mean([r["iwl"][:n] for r in rs], 0), ciwl=np.mean([r["ciwl"][:n] for r in rs], 0),
                        seeds=rs)
    return out


def first_at(steps, y, thr):
    i = np.flatnonzero(y >= thr)
    return float(steps[i[0]]) if len(i) else np.nan


# ---------------------------------------------------------------- model
def time_grid():
    t = [0.0]
    while t[-1] < T_END:
        t.append(t[-1] + min(max(5.0, t[-1] / 150), DT_MAX))
    return np.array(t)


TGRID = time_grid()


def simulate(prm, att, ctrl, cost=True):
    """Euler-integrate the model for arrays of (attention LR, control LR). Returns t, icl, iwl, u, a.

    If prm has "sigma" and "s_a" (and no "k_a"), the attention update is the Adam-normalized variant.
    cost=False drops the IWL-dependent cost term (lam = 0).
    """
    r_w, r_u, lam, a0 = prm["r_w"], prm["r_u"], prm["lam"], prm["a0"]
    adam = "k_a" not in prm
    att, ctrl = np.atleast_1d(np.asarray(att, float)), np.atleast_1d(np.asarray(ctrl, float))
    w, u, a = np.zeros_like(att), np.zeros_like(att), np.full_like(att, a0)
    rec = {k: np.empty((len(TGRID), len(att))) for k in ("icl", "iwl", "u", "a")}
    for i in range(len(TGRID)):
        p = w * w / (1 + w * w)
        z = a * u
        q = z * z / (1 + z * z)
        rec["icl"][i], rec["iwl"][i], rec["u"][i], rec["a"][i] = 0.5 + 0.5 * q, p, u, a
        if i == len(TGRID) - 1:
            break
        dt = TGRID[i + 1] - TGRID[i]
        e_n = 1 - p
        e_b = e_n * (1 - q)
        g = PI * e_n * u * 2 * z / (1 + z * z) ** 2 - (lam * p * a if cost else 0.0)
        w = w + dt * ctrl * r_w * (PI * e_b + (1 - PI) * e_n)
        u = u + dt * ctrl * r_u * PI * e_b * (1 - u)
        da = prm["s_a"] * g / np.sqrt(g * g + prm["sigma"] ** 2) if adam else prm["k_a"] * g
        a = np.maximum(a + dt * att * da, 1e-12)
    return TGRID, rec["icl"], rec["iwl"], rec["u"], rec["a"]


# ---------------------------------------------------------------- fit
def fit_targets(cm):
    """Cells used in the fit (attention LR <= 1e-3) and log-spaced comparison steps."""
    keys = [k for k in cm if k[0] <= 1e-3]
    idx = {}
    for k in keys:
        n = len(cm[k]["steps"])
        idx[k] = np.concatenate([[0], np.unique(np.round(np.geomspace(1, n - 1, 45)).astype(int))])
    return keys, idx


def loss(prm, cm, keys, idx, peak_weight=0.0):
    """Sum of squared errors on seed-mean ICL and IWL curves at log-spaced steps (+ optional peak-ICL term)."""
    t, icl, iwl, _, _ = simulate(prm, [k[0] for k in keys], [k[1] for k in keys])
    err = 0.0
    for j, k in enumerate(keys):
        err += peak_weight * (icl[:, j].max() - cm[k]["icl"].max()) ** 2
        ix = idx[k]
        s = cm[k]["steps"][ix]
        err += np.sum((np.interp(s, t, icl[:, j]) - cm[k]["icl"][ix]) ** 2)
        err += np.sum((np.interp(s, t, iwl[:, j]) - cm[k]["iwl"][ix]) ** 2)
    return err


def nelder_mead(f, x0, step=0.4, iters=400, tol=1e-6):
    n = len(x0)
    xs = [np.array(x0, float)] + [np.array(x0, float) + step * np.eye(n)[i] for i in range(n)]
    fs = [f(x) for x in xs]
    for _ in range(iters):
        o = np.argsort(fs)
        xs, fs = [xs[i] for i in o], [fs[i] for i in o]
        if abs(fs[-1] - fs[0]) < tol:
            break
        c = np.mean(xs[:-1], 0)
        xr = c + (c - xs[-1])
        fr = f(xr)
        if fr < fs[0]:
            xe = c + 2 * (c - xs[-1])
            fe = f(xe)
            xs[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fs[-2]:
            xs[-1], fs[-1] = xr, fr
        else:
            xc = c + 0.5 * (xs[-1] - c)
            fc = f(xc)
            if fc < fs[-1]:
                xs[-1], fs[-1] = xc, fc
            else:
                xs = [xs[0]] + [xs[0] + 0.5 * (x - xs[0]) for x in xs[1:]]
                fs = [fs[0]] + [f(x) for x in xs[1:]]
    i = int(np.argmin(fs))
    return xs[i], fs[i]


def fit(cm, starts, fixed=None, peak_weight=PEAK_WEIGHT):
    """Nelder-Mead on log-parameters; names in `fixed` are held at the given values."""
    fixed = fixed or {}
    free = [k for k in NAMES if k not in fixed]
    keys, idx = fit_targets(cm)

    def prm_of(logx):
        return {**fixed, **dict(zip(free, np.exp(logx)))}

    def f(logx):
        return loss(prm_of(logx), cm, keys, idx, peak_weight)

    best = None
    for s in starts:
        x, v = nelder_mead(f, np.log([s[k] for k in free]))
        x, v = nelder_mead(f, x, step=0.15)  # restart to escape a collapsed simplex
        print(f"  start -> loss {v:.3f}  " + " ".join(f"{k}={e:.3g}" for k, e in prm_of(x).items()), flush=True)
        if best is None or v < best[1]:
            best = (x, v)
    return prm_of(best[0]), best[1]


# ---------------------------------------------------------------- summaries
def summarize(prm, cm):
    keys = sorted(cm)
    t, icl, iwl, _, _ = simulate(prm, [k[0] for k in keys], [k[1] for k in keys])
    rows = []
    for j, k in enumerate(keys):
        c = cm[k]
        rows.append(dict(
            att=k[0], ctrl=k[1],
            peak_obs=c["icl"].max(), peak_mod=icl[:, j].max(),
            icl_on_obs=first_at(c["steps"], c["icl"], 0.6), icl_on_mod=first_at(t, icl[:, j], 0.6),
            iwl_on_obs=first_at(c["steps"], c["iwl"], 0.1), iwl_on_mod=first_at(t, iwl[:, j], 0.1),
            icl_end_obs=c["icl"][-1], icl_end_mod=icl[-1, j], iwl_end_obs=c["iwl"][-1], iwl_end_mod=iwl[-1, j],
        ))
    return rows


def print_summary(rows):
    print(f"{'att':>7} {'ctrl':>7} | {'peakICL obs/mod':>15} | {'ICL>=.6 obs/mod (k)':>19} | "
          f"{'IWL>=.1 obs/mod (k)':>19} | {'end ICL obs/mod':>15}")
    for r in rows:
        print(f"{r['att']:7.0e} {r['ctrl']:7.0e} | {r['peak_obs']:6.2f} / {r['peak_mod']:5.2f} | "
              f"{r['icl_on_obs']/1e3:8.1f} / {r['icl_on_mod']/1e3:7.1f} | "
              f"{r['iwl_on_obs']/1e3:8.1f} / {r['iwl_on_mod']/1e3:7.1f} | "
              f"{r['icl_end_obs']:6.2f} / {r['icl_end_mod']:5.2f}")


# ---------------------------------------------------------------- figures
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def kfmt(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1e3:g}k"))


def heatmap(ax, vals, title, vmin=0.5, vmax=1.0, cmap="Blues"):
    ax.imshow(vals, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            dark = np.isfinite(v) and (v - vmin) / (vmax - vmin) > 0.55
            ax.text(j, i, "-" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if dark else INK)
    ax.set_xticks(range(len(CTRL)), [f"{c:g}" for c in CTRL], fontsize=8)
    ax.set_yticks(range(len(ATT)), [f"{a:g}" for a in ATT], fontsize=8)
    ax.set_xlabel("control LR", fontsize=9)
    ax.set_ylabel("attention LR", fontsize=9)
    ax.set_title(title, fontsize=10, color=INK)


def fig_peak(prm, cm):
    obs = np.full((len(ATT), len(CTRL)), np.nan)
    att = np.array([a for a in ATT for _ in CTRL])
    ctrl = np.array([c for _ in ATT for c in CTRL])
    _, icl, _, _, _ = simulate(prm, att, ctrl)
    mod = icl.max(0).reshape(len(ATT), len(CTRL))
    for i, a in enumerate(ATT):
        for j, c in enumerate(CTRL):
            if (a, c) in cm:
                obs[i, j] = cm[(a, c)]["icl"].max()
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.8), constrained_layout=True)
    heatmap(axs[0], obs, "Observed peak held-out ICL (seed mean)")
    heatmap(axs[1], mod, "Race model peak ICL")
    for ax in axs:
        ax.axhline(2.5, color=ORANGE, lw=1.0, ls="--")
    axs[1].text(1.5, 2.62, "attention LR 3e-3: not fitted (norm blow-up)", ha="center", fontsize=7, color=ORANGE)
    fig.savefig(FIGS / "9_race_model_peak_icl.png", dpi=150)
    plt.close(fig)


def fig_iwl_onset(prm, cm):
    fig, ax = plt.subplots(figsize=(5.2, 3.8), constrained_layout=True)
    style(ax)
    for k, c in cm.items():
        if k[0] > 1e-3:
            continue
        for r in c["seeds"]:
            ax.scatter(k[1] * (1 + 0.06 * np.log10(k[0] / 3e-4)), first_at(r["steps"], r["iwl"], 0.1),
                       s=14, color=BLUE, alpha=0.6, lw=0, label="observed (each run, att LR <= 1e-3)")
    cs = np.geomspace(2e-5, 1.5e-3, 25)
    for att, ls in ((1e-4, "-"), (1e-3, "--")):
        t, _, iwl, _, _ = simulate(prm, np.full_like(cs, att), cs)
        ax.plot(cs, [first_at(t, iwl[:, j], 0.1) for j in range(len(cs))], color=ORANGE, lw=1.2, ls=ls,
                label=f"model, attention LR {att:g}")
    ax.plot(cs, 3.2 / cs, color=MUTED, lw=0.8, ls=":", label="1 / control LR reference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("control LR", fontsize=9)
    ax.set_ylabel("step where IWL (train drawings) first reaches 0.1", fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    keep = dict(zip(labels, handles))
    ax.legend(keep.values(), keep.keys(), fontsize=7, frameon=False)
    ax.set_title("IWL onset vs control LR", fontsize=10, color=INK)
    fig.savefig(FIGS / "9_race_model_iwl_onset.png", dpi=150)
    plt.close(fig)


CURVE_CELLS = [((1e-4, 3e-4), "no ICL"), ((3e-4, 3e-4), "borderline"), ((1e-4, 1e-4), "borderline"),
               ((1e-3, 3e-4), "strong ICL"), ((1e-3, 3e-5), "strong ICL, slow control"), ((1e-4, 3e-5), "low att LR, ICL")]


def fig_curves(prm, cm):
    keys = [k for k, _ in CURVE_CELLS]
    t, icl, iwl, _, _ = simulate(prm, [k[0] for k in keys], [k[1] for k in keys])
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True, sharey=True)
    for j, ((k, label), ax) in enumerate(zip(CURVE_CELLS, axs.flat)):
        style(ax)
        for r in cm[k]["seeds"]:
            s = np.maximum(r["steps"], 1)
            ax.plot(s, r["icl"], color=BLUE, lw=0.6, alpha=0.45)
            ax.plot(s, r["iwl"], color=ORANGE, lw=0.6, alpha=0.45)
            if len(r["ck_steps"]):
                ax.plot(np.maximum(r["ck_steps"], 1), r["ck_icl"], color=BLUE, lw=0.6, alpha=0.45)
                ax.plot(np.maximum(r["ck_steps"], 1), r["ck_iwl"], color=ORANGE, lw=0.6, alpha=0.45)
        ax.plot(t[1:], icl[1:, j], color=BLUE, lw=1.6, label="ICL held-out (model)")
        ax.plot(t[1:], iwl[1:, j], color=ORANGE, lw=1.6, label="IWL train (model)")
        ax.set_xscale("log")
        ax.set_xlim(300, T_END)
        ax.set_ylim(0, 1)
        ax.set_title(f"att {k[0]:g}, ctrl {k[1]:g}: {label}", fontsize=9, color=INK)
        ax.set_xlabel("step", fontsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel("accuracy", fontsize=9)
    axs[0, 0].plot([], [], color=MUTED, lw=0.6, label="observed runs (thin)")
    axs[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.savefig(FIGS / "9_race_model_curves.png", dpi=140)
    plt.close(fig)


def fig_ablation(prm, cm):
    """Peak and final ICL vs attention LR at control LR 3e-4: fitted model, no IWL cost, Adam-normalized variant."""
    atts = np.geomspace(1e-5, 2e-3, 30)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    for ax in axs:
        style(ax)
    for p_, kw, lab, col, ls in ((prm, dict(), "fitted model", INK, "-"),
                                 (prm, dict(cost=False), "fitted model without IWL-dependent cost (lam=0)", ORANGE, ":"),
                                 (ADAM_VARIANT, dict(), "Adam-normalized variant (sigma=0.01, a0=1e-3)", BLUE, "--")):
        t, icl, _, _, _ = simulate(p_, atts, np.full_like(atts, 3e-4), **kw)
        axs[0].plot(atts, icl.max(0), color=col, lw=1.3, ls=ls, label=lab)
        axs[1].plot(atts, icl[-1], color=col, lw=1.3, ls=ls, label=lab)
    for k, c in cm.items():
        if k[1] == 3e-4:
            axs[0].scatter(k[0], c["icl"].max(), s=16, color=MUTED, zorder=3)
            axs[1].scatter(k[0], c["icl"][-1], s=16, color=MUTED, zorder=3)
    axs[0].scatter([], [], s=16, color=MUTED, label="observed (seed mean)")
    for ax, ttl in zip(axs, ("peak ICL over 625k steps", "ICL at step 625k")):
        ax.set_xscale("log")
        ax.set_ylim(0.45, 1.0)
        ax.set_xlabel("attention LR (control LR 3e-4)", fontsize=9)
        ax.set_ylabel("held-out ICL accuracy", fontsize=9)
        ax.set_title(ttl, fontsize=10, color=INK)
    axs[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.savefig(FIGS / "9_race_model_ablation.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fit", action="store_true")
    args = ap.parse_args()
    cm = cells(load_runs())
    print(f"loaded {sum(len(c['seeds']) for c in cm.values())} runs in {len(cm)} cells")
    if args.no_fit:
        prm = FITTED
    else:
        t0 = time.time()
        starts = [dict(r_w=0.105, r_u=4.7, lam=1.4, k_a=1.25, a0=0.02),
                  dict(r_w=0.107, r_u=2.6, lam=1.4, k_a=1.0, a0=0.17),
                  dict(r_w=0.1, r_u=5, lam=3, k_a=3, a0=1e-3)]
        prm, v = fit(cm, starts)
        print(f"fit done in {time.time()-t0:.0f}s, loss {v:.3f}")
    print("params: " + ", ".join(f"{k}={prm[k]:.4g}" for k in NAMES))
    keys, idx = fit_targets(cm)
    print(f"curve SSE {loss(prm, cm, keys, idx):.3f} (Adam variant {loss(ADAM_VARIANT, cm, keys, idx):.3f}); "
          f"points: {sum(2 * len(i) for i in idx.values())}")
    rows = summarize(prm, cm)
    print_summary(rows)
    fitted = [r for r in rows if r["att"] <= 1e-3]
    print(f"peak-ICL RMSE (att <= 1e-3): {np.sqrt(np.mean([(r['peak_obs'] - r['peak_mod'])**2 for r in fitted])):.3f}")
    FIGS.mkdir(exist_ok=True)
    fig_peak(prm, cm)
    fig_iwl_onset(prm, cm)
    fig_curves(prm, cm)
    fig_ablation(prm, cm)


if __name__ == "__main__":
    main()
