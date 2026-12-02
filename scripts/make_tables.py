"""Regenerate the numbers in the paper's tab:grid and tab:sweep from committed data.

Usage:
    python scripts/make_tables.py [results/drawer50]
    python scripts/make_tables.py results/drawer50 --seeds 0,1,2,3,4

For the freeze table (tab:freeze), see scripts/plot_freeze.py which writes
freeze_summary.md alongside its figure.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np


def load_runs(root):
    runs = []
    for f in glob.glob(str(root / "runs/**/validation.jsonl"), recursive=True):
        cfg = json.load(open(f.replace("validation.jsonl", "config.json")))
        recs = [json.loads(line) for line in open(f)]
        step0 = Path(f).with_name("step0_validation.json")
        if step0.exists():
            recs = [json.loads(step0.read_text())] + recs
        runs.append(dict(
            att=cfg["optimizer"]["lr"],
            ctrl=cfg["optimizer"]["control"]["lr"],
            seed=cfg["seeds"]["initialization"],
            recs=recs,
        ))
    return runs


def series(recs, ev, key):
    return np.array([r["step"] for r in recs]), np.array([r["metrics"][ev][key] for r in recs])


def peak_icl(recs):
    return series(recs, "icl_heldout", "restricted_accuracy")[1].max()


def final_val(recs, ev, key):
    return series(recs, ev, key)[1][-1]


def tab_grid(runs, seeds):
    ATT = [3e-3, 1e-3, 3e-4, 1e-4]
    CTRL = [3e-5, 1e-4, 3e-4, 1e-3]
    use_all = seeds == "all"

    if use_all:
        print("## tab:grid  (peak held-out ICL, mean +/- s.d. over all seeds)\n")
    else:
        print("## tab:grid  (peak held-out ICL, mean over seeds %s)\n" % ",".join(map(str, seeds)))
    header = "| Attention LR \\ control LR | " + " | ".join(f"{c:g}" for c in CTRL) + " |"
    sep = "|---|" + "|".join(["---"] * len(CTRL)) + "|"
    print(header)
    print(sep)
    for a in ATT:
        vals = []
        for c in CTRL:
            if use_all:
                g = [r for r in runs if np.isclose(r["att"], a) and np.isclose(r["ctrl"], c)]
            else:
                g = [r for r in runs if np.isclose(r["att"], a) and np.isclose(r["ctrl"], c) and r["seed"] in seeds]
            if g:
                v_list = [peak_icl(r["recs"]) for r in g]
                mean = np.mean(v_list)
                if use_all and len(g) > 1:
                    vals.append(f"{mean:.2f} +/- {np.std(v_list, ddof=1):.2f} (n={len(g)})")
                else:
                    vals.append(f"{mean:.2f}")
            else:
                vals.append("--")
        print(f"| {a:g} | " + " | ".join(vals) + " |")
    print()


def tab_sweep(runs, seeds):
    LRS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    CTRL_LR = 3e-4
    use_all = seeds == "all"

    if use_all:
        print("## tab:sweep  (control LR %g, all seeds)\n" % CTRL_LR)
    else:
        print("## tab:sweep  (control LR %g, seeds %s)\n" % (CTRL_LR, ",".join(map(str, seeds))))
    print("| Attention LR | Peak held-out ICL | Final IWL, training drawings | Final IWL, held-out drawings |")
    print("|---|---|---|---|")
    for lr in LRS:
        if use_all:
            g = [r for r in runs if np.isclose(r["att"], lr) and np.isclose(r["ctrl"], CTRL_LR)]
        else:
            g = [r for r in runs if np.isclose(r["att"], lr) and np.isclose(r["ctrl"], CTRL_LR) and r["seed"] in seeds]
        if not g:
            print(f"| {lr:g} | -- | -- | -- |")
            continue
        peaks = [peak_icl(r["recs"]) for r in g]
        iwl_train = [final_val(r["recs"], "iwl_train", "full_accuracy") for r in g]
        iwl_val = [final_val(r["recs"], "iwl_val", "full_accuracy") for r in g]

        n = len(g)
        mean_p = np.mean(peaks)
        if use_all and n > 1:
            p_str = f"{mean_p:.2f} +/- {np.std(peaks, ddof=1):.2f} (n={n})"
        elif n > 1 and max(peaks) - min(peaks) > 0.02:
            p_str = f"{mean_p:.2f} [{min(peaks):.2f}--{max(peaks):.2f}]"
        else:
            p_str = f"{mean_p:.2f}"

        mean_it = np.mean(iwl_train)
        if use_all and n > 1:
            it_str = f"{mean_it:.2f} +/- {np.std(iwl_train, ddof=1):.2f} (n={n})"
        else:
            it_str = f"{mean_it:.2f}"

        mean_iv = np.mean(iwl_val)
        if use_all and n > 1:
            iv_str = f"{mean_iv:.2f} +/- {np.std(iwl_val, ddof=1):.2f} (n={n})"
        else:
            iv_str = f"{mean_iv:.2f}"

        print(f"| {lr:g} | {p_str} | {it_str} | {iv_str} |")
    print()


def main():
    parser = argparse.ArgumentParser(description="Regenerate paper tables from committed metric logs.")
    parser.add_argument("root", nargs="?", default="results/drawer50", help="Results directory")
    parser.add_argument("--seeds", default=None,
                        help="Comma-separated seed list (default: 0,1 for grid, 0,1,2 for sweep)")
    args = parser.parse_args()

    root = Path(args.root)
    runs = load_runs(root)
    if not runs:
        print(f"No runs found under {root}/runs/", file=sys.stderr)
        sys.exit(1)

    if args.seeds == "all":
        grid_seeds = "all"
        sweep_seeds = "all"
    elif args.seeds is not None:
        seeds = list(map(int, args.seeds.split(",")))
        grid_seeds = seeds
        sweep_seeds = seeds
    else:
        grid_seeds = [0, 1]
        sweep_seeds = [0, 1, 2]

    tab_grid(runs, grid_seeds)
    tab_sweep(runs, sweep_seeds)
    print("## tab:freeze\n")
    print("Run `scripts/plot_freeze.py` to generate `freeze_summary.md` alongside the figure.")
    print("See results/drawer50/figs/freeze_summary.md if it already exists.\n")


if __name__ == "__main__":
    main()
