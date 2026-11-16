"""Singh-style ICL/IWL/CIWL dynamics plots.

One panel per (optimizer x burstiness). Curves: ICL (icl_singh, icl_heldout),
IWL, CIWL on shared axes. X = training sequences (log scale option).
Mean over seeds with min-max band.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_singh_runs(runs_dir):
    """Scan for Singh-style runs and collect validation curves."""
    runs = []
    for config_path in sorted(Path(runs_dir).rglob("config.json")):
        config = json.loads(config_path.read_text())
        if config.get("model", {}).get("style") != "singh":
            continue
        val_path = config_path.parent / "validation.jsonl"
        if not val_path.exists():
            continue
        optimizer = config["optimizer"]["name"]
        p_bursty = config["training"]["p_bursty"]
        seed = config["seeds"]["initialization"]
        batch_size = config["training"]["batch_size"]
        entries = []
        for line in val_path.read_text().strip().splitlines():
            row = json.loads(line)
            step = row["step"]
            sequences = step * batch_size
            entries.append({"step": step, "sequences": sequences, "metrics": row["metrics"]})
        runs.append({
            "optimizer": optimizer,
            "p_bursty": p_bursty,
            "seed": seed,
            "entries": entries,
            "run_dir": str(config_path.parent),
        })
    return runs


METRIC_MAP = {
    "icl_singh": ("restricted_accuracy", "ICL (train)"),
    "icl_heldout": ("restricted_accuracy", "ICL (heldout)"),
    "iwl": ("full_accuracy", "IWL"),
    "ciwl": ("restricted_accuracy", "CIWL"),
    "flip": ("restricted_accuracy", "Flip"),
}


def plot_singh_runs(runs_dir, output, log_x=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    runs = _load_singh_runs(runs_dir)
    if not runs:
        raise ValueError("No Singh-style runs found")

    panels = defaultdict(list)
    for run in runs:
        key = (run["optimizer"], run["p_bursty"])
        panels[key].append(run)

    all_rows = []

    for (opt, pb), panel_runs in sorted(panels.items()):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.set_title(f"{opt} | p_bursty={pb}")
        ax.set_xlabel("Training sequences" + (" (log)" if log_x else ""))
        ax.set_ylabel("Accuracy")
        if log_x:
            ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)

        for mode, (metric_key, label) in METRIC_MAP.items():
            curves_by_seq = defaultdict(list)
            for run in panel_runs:
                for entry in run["entries"]:
                    if mode in entry["metrics"] and metric_key in entry["metrics"][mode]:
                        curves_by_seq[entry["sequences"]].append(entry["metrics"][mode][metric_key])
                        all_rows.append(dict(
                            optimizer=opt,
                            p_bursty=pb,
                            seed=run["seed"],
                            sequences=entry["sequences"],
                            mode=mode,
                            metric=metric_key,
                            value=entry["metrics"][mode][metric_key],
                        ))

            if not curves_by_seq:
                continue
            xs = sorted(curves_by_seq.keys())
            means = [np.mean(curves_by_seq[x]) for x in xs]
            mins = [np.min(curves_by_seq[x]) for x in xs]
            maxs = [np.max(curves_by_seq[x]) for x in xs]
            ax.plot(xs, means, label=label)
            ax.fill_between(xs, mins, maxs, alpha=0.15)

        ax.legend(fontsize=8)
        fig.tight_layout()
        name = f"singh_{opt}_bursty{int(pb * 100)}"
        fig.savefig(output / (name + ".png"), dpi=140)
        fig.savefig(output / (name + ".svg"))
        plt.close(fig)

    if all_rows:
        csv_path = output / "singh_curves.csv"
        with open(csv_path, "w") as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_rows)

    return output / "singh_curves.csv" if all_rows else output
