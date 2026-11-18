"""Small explicit YAML composition; all paths are relative to the invocation directory."""

import copy
import hashlib
import json
from pathlib import Path

import yaml


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else value
        )
    return result


def load_config(path, stack=()):
    path = Path(path).resolve()
    if path in stack:
        raise ValueError("Cyclic config inheritance")
    raw = yaml.safe_load(path.read_text())
    result = {}
    for parent in raw.pop("extends", []):
        result = merge(result, load_config(path.parent / parent, (*stack, path)))
    return merge(result, raw)


def validate(config):
    d, m, t = config["dataset"], config["model"], config["training"]
    if d.get("split_mode") == "drawer_alpha":
        dc = d.get("drawer_counts", [])
        if len(dc) != 2 or sum(dc) != 20 or any(n < 0 for n in dc):
            raise ValueError("drawer_counts must be 2 non-negative ints summing to 20")
    else:
        if sum(d["counts"]) != 1623 or d["counts"][0] < 4:
            raise ValueError("Split counts must sum to 1623")
    if m["width"] % m["heads"] or m["width"] % 2:
        raise ValueError("Width must be even and divisible by heads")
    if min(t["batch_size"], t["accumulation_steps"], t["max_steps"]) < 1:
        raise ValueError("Training sizes must be positive")
    if not 0 <= t["p_bursty"] <= 1:
        raise ValueError("p_bursty must be in [0, 1]")
    if t["precision"] not in ("fp32", "bf16", "fp16"):
        raise ValueError("Unknown precision")
    if t["schedule"] not in ("inverse_sqrt", "constant"):
        raise ValueError("Unknown schedule")
    return config
