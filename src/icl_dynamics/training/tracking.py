import json
import os
from pathlib import Path

from icl_dynamics.config import digest


def config_identity(config):
    import copy

    body = copy.deepcopy(config)
    body["training"].pop("max_steps", None)  # Extending the observation horizon is a resume.
    return digest(body)


def run_directory(config):
    m = config["model"]
    return (
        Path(config["output_root"])
        / config["experiment"]
        / f"gpt_{m['layers']}l_{m['width']}d"
        / config["optimizer"]["name"]
        / f"seed_{config['seeds']['initialization']}"
        / config_identity(config)[:16]
    )


def append_json(path, row):
    with open(path, "a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()


def trim_log(path, step):
    path = Path(path)
    if path.exists():
        # A crash can leave a partial last line or metrics ahead of the durable checkpoint.
        rows = []
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["step"] <= step:
                rows.append(row)
        temp = path.with_suffix(".tmp")
        temp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        os.replace(temp, path)
