import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_runs(runs_dir, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(Path(runs_dir).rglob("config.json")):
        config = json.loads(path.read_text())
        # Dataset, architecture, condition and optimizer all remain explicit in exported data.
        label = f"{config['dataset']['name']}/{config['experiment']}/{config['model']['layers']}L/{config['optimizer']['name']}/seed{config['seeds']['initialization']}/{path.parent.name}"
        for kind, filename in [("training", "train.jsonl"), ("validation", "validation.jsonl")]:
            log = path.parent / filename
            if not log.exists():
                continue
            for line in log.read_text().splitlines():
                item = json.loads(line)
                metrics = (
                    {"loss": item["loss"]}
                    if kind == "training"
                    else {
                        mode + "/" + metric: value
                        for mode, values in item["metrics"].items()
                        for metric, value in values.items()
                        if metric != "episodes"
                    }
                )
                rows.extend(
                    dict(
                        run=label,
                        dataset=config["dataset"]["name"],
                        kind=kind,
                        step=item["step"],
                        metric=key,
                        value=value,
                    )
                    for key, value in metrics.items()
                )
    if not rows:
        raise ValueError("No completed training metrics found")
    with open(output / "curves.csv", "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for dataset in sorted({r["dataset"] for r in rows}):
        for metric in sorted({r["metric"] for r in rows if r["dataset"] == dataset}):
            fig, ax = plt.subplots(figsize=(9, 5))
            subset = [r for r in rows if r["dataset"] == dataset and r["metric"] == metric]
            for run in sorted({r["run"] for r in subset}):
                points = sorted([r for r in subset if r["run"] == run], key=lambda r: r["step"])
                ax.plot([r["step"] for r in points], [r["value"] for r in points], label=run)
            ax.set(xlabel="Optimizer updates", ylabel=metric, title=dataset)
            ax.legend(fontsize=5)
            fig.tight_layout()
            name = dataset + "_" + metric.replace("/", "_")
            fig.savefig(output / (name + ".png"), dpi=140)
            fig.savefig(output / (name + ".svg"))
            plt.close(fig)
    return output / "curves.csv"
