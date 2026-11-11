import json
from pathlib import Path

from icl_dynamics.config import digest
from .omniglot import atomic_json
from .episodes import rng_for, sample_icl_episode, sample_no_support_episode, sample_context_override_episode


def bank_path(data, split, seed, count):
    return data.path / "banks" / f"{split}_{seed}_{count}.json"


def make_bank(data, split, seed, count):
    if split not in ("val", "test") or count < 1:
        raise ValueError("Expected val/test and positive episode count")
    modes = ["familiar_icl", "iwl", "override"]
    if data.classes[split]:
        modes.insert(0, "heldout_icl")
    banks = {}
    for mode_index, mode in enumerate(modes):
        records = []
        for i in range(count):
            rng = rng_for(seed, mode_index, i)
            if mode == "heldout_icl":
                item = sample_icl_episode(data, rng, split)
            elif mode == "familiar_icl":
                item = sample_icl_episode(data, rng, "train")
            elif mode == "override":
                item = sample_context_override_episode(data, rng)
            else:
                item = sample_no_support_episode(data, rng)
            records.append(item)
        banks[mode] = records
    # These use precisely the same queries/targets as their contextual counterparts.
    if "heldout_icl" in banks:
        banks["no_context"] = banks["heldout_icl"]
    banks["no_context_iwl"] = banks["iwl"]
    body = dict(schema=1, split=split, seed=seed, count=count, split_hash=data.split_hash, banks=banks)
    path = bank_path(data, split, seed, count)
    if path.exists() and json.loads(path.read_text()) != body:
        raise ValueError("Refusing to overwrite an incompatible immutable bank")
    atomic_json(path, body)
    return path


def load_bank(path, data):
    bank = json.loads(Path(path).read_text())
    if bank["split_hash"] != data.split_hash:
        raise ValueError("Evaluation bank belongs to a different dataset split")
    return bank, digest(bank)
