"""Evaluate all saved checkpoints up to a max step, plus parameter norms, for each run under a root.

Writes checkpoint_evals.jsonl in each run dir: one line per checkpoint with
{"step", "metrics" (same evals as training), "param_norms" {name: L2 norm}}.

Usage (on the machine with checkpoints):
    python scripts/eval_checkpoints.py runs/drawer_bursty50 --max-step 50000
"""

import argparse
import json
import re
from pathlib import Path

import torch

from icl_dynamics.data.omniglot import Dataset
from icl_dynamics.data.singh_eval_banks import load_singh_bank, singh_bank_path
from icl_dynamics.data.singh_sampler import SinghEvalBank
from icl_dynamics.evaluation.singh_metrics import evaluate_singh
from icl_dynamics.models.singh_transformer import SinghClassifier
from icl_dynamics.training.checkpoints import load_checkpoint
from icl_dynamics.training.singh_runner import _load_features

parser = argparse.ArgumentParser()
parser.add_argument("root")
parser.add_argument("--max-step", type=int, default=50000)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache = {}
for run in sorted({p.parent.parent for p in Path(args.root).glob("**/checkpoints/step_*.pt")}):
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

    ckpts = sorted((int(re.search(r"step_(\d+)", p.name).group(1)), p) for p in (run / "checkpoints").glob("step_*.pt"))
    lines = []
    model = SinghClassifier(config["model"], data.n_labels).to(device)
    for step, path in ckpts:
        if step > args.max_step:
            continue
        state = load_checkpoint(path)
        assert state["global_step"] == step, f"step mismatch: {path}"
        model.load_state_dict(state["model_state"])
        metrics = evaluate_singh(model, banks, config["evaluation"]["batch_size"])
        norms = {n: p.detach().norm().item() for n, p in model.named_parameters()}
        lines.append(json.dumps({"step": step, "metrics": metrics, "param_norms": norms}, sort_keys=True))
    (run / "checkpoint_evals.jsonl").write_text("\n".join(lines) + "\n")
    print(run, len(lines), "checkpoints", flush=True)
