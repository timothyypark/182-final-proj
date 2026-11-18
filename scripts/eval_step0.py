"""Evaluate each run's step-0 checkpoint on its eval bank and write step0_validation.json in the run dir.

Usage (on the machine with checkpoints): python scripts/eval_step0.py runs/drawer_bursty50
Checks that the dataset split and eval bank hashes match the run's provenance.json.
"""

import json
import sys
from pathlib import Path

import torch

from icl_dynamics.data.omniglot import Dataset
from icl_dynamics.data.singh_eval_banks import load_singh_bank, singh_bank_path
from icl_dynamics.data.singh_sampler import SinghEvalBank
from icl_dynamics.evaluation.singh_metrics import evaluate_singh
from icl_dynamics.models.singh_transformer import SinghClassifier
from icl_dynamics.training.checkpoints import load_checkpoint
from icl_dynamics.training.singh_runner import _load_features

root = Path(sys.argv[1])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache = {}
for ckpt in sorted(root.glob("**/checkpoints/step_000000.pt")):
    run = ckpt.parent.parent
    config = json.loads((run / "config.json").read_text())
    prov = json.loads((run / "provenance.json").read_text())
    key = json.dumps(config["dataset"], sort_keys=True)
    if key not in cache:
        data = Dataset(config["dataset"])
        features, _ = _load_features(config, device)
        split = "drawer" if data.has_drawer_split else "val"
        bank, bank_hash = load_singh_bank(
            singh_bank_path(data, split, config["seeds"]["evaluation"], config["evaluation"]["episodes"]), data)
        banks = {m: SinghEvalBank(r, features, data.T, device) for m, r in bank["banks"].items()}
        cache[key] = (data, bank_hash, banks)
    data, bank_hash, banks = cache[key]
    assert data.split_hash == prov["dataset_split_hash"], f"split hash mismatch: {run}"
    assert bank_hash in prov["evaluation_bank_hashes"].values(), f"bank hash mismatch: {run}"
    state = load_checkpoint(ckpt)
    assert state["global_step"] == 0, f"not a step-0 checkpoint: {ckpt}"
    model = SinghClassifier(config["model"], data.n_labels).to(device)
    model.load_state_dict(state["model_state"])
    metrics = evaluate_singh(model, banks, config["evaluation"]["batch_size"])
    (run / "step0_validation.json").write_text(json.dumps({"metrics": metrics, "step": 0}, sort_keys=True) + "\n")
    print(run.relative_to(root), "icl_heldout", metrics["icl_heldout"].get("restricted_accuracy"),
          "ciwl_val", metrics["ciwl_val"].get("restricted_accuracy"))
