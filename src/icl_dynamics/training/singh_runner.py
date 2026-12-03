"""Training loop for Singh-style experiments with precomputed features."""

import copy
import fcntl
import json
import re
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from icl_dynamics.config import digest, validate
from icl_dynamics.data.omniglot import Dataset, atomic_json, file_hash
from icl_dynamics.data.singh_sampler import SinghSampler, SinghEvalBank
from icl_dynamics.data.singh_eval_banks import singh_bank_path, load_singh_bank
from icl_dynamics.models.singh_transformer import SinghClassifier
from icl_dynamics.optim.factory import build_singh_optimizers
from icl_dynamics.evaluation.singh_metrics import evaluate_singh
from .checkpoints import load_checkpoint, save_checkpoint, rng_state, restore_rng
from .tracking import run_directory, append_json, config_identity, trim_log

DIVERGED_EXIT_CODE = 2


class SinghDivergedError(Exception):
    def __init__(self, step, run_dir):
        self.step = step
        self.run_dir = run_dir
        super().__init__(f"Training diverged at step {step} in {run_dir}")


FREEZE_SUBGROUPS = ("ctl_proj", "ctl_labelemb", "ctl_head", "ctl_normpos", "ctl_tables")
ALL_FREEZE_GROUPS = ("control", "treatment") + FREEZE_SUBGROUPS

_SUBGROUP_PATTERNS = {
    "ctl_proj": [re.compile(r"^feature_proj\.")],
    "ctl_labelemb": [re.compile(r"^label_embedding\.")],
    "ctl_head": [re.compile(r"^head\.")],
    "ctl_normpos": [
        re.compile(r"^transformer\.blocks\.\d+\.norm\."),
        re.compile(r"^transformer\.final_norm\."),
        re.compile(r"^transformer\.position_embedding\."),
    ],
    "ctl_tables": [
        re.compile(r"^label_embedding\."),
        re.compile(r"^head\."),
    ],
}


def _param_matches_subgroup(name, subgroup):
    return any(p.search(name) for p in _SUBGROUP_PATTERNS[subgroup])


def _setup_subgroup_freeze(bundle, model, subgroup):
    """Split the control optimizer so params matching *subgroup* are in their own param_groups.

    Returns the list of param_group dicts that should be frozen (lr set to 0).
    The optimizer keeps the same hyperparameters for every group; only the lr of the
    frozen groups will be zeroed later in the training loop.
    """
    control_opt = bundle.optimizers[1]
    name_map = {id(p): n for n, p in model.named_parameters()}

    frozen_params = []
    unfrozen_params = []
    for pg in control_opt.param_groups:
        for p in pg["params"]:
            pname = name_map[id(p)]
            if _param_matches_subgroup(pname, subgroup):
                frozen_params.append(p)
            else:
                unfrozen_params.append(p)

    if not frozen_params:
        raise ValueError(f"No control params matched subgroup {subgroup!r}")

    template = {k: v for k, v in control_opt.param_groups[0].items() if k != "params"}
    control_opt.param_groups.clear()
    control_opt.add_param_group({"params": unfrozen_params, **template})
    frozen_group = {"params": frozen_params, **template}
    control_opt.add_param_group(frozen_group)
    return [frozen_group]


def _log_checkpoint_schedule():
    """Absolute log-spaced checkpoint steps: step 0 plus ~10 per decade from 100 to 2,000,000."""
    steps = {0}
    start = 2.0  # log10(100)
    end = math.log10(2_000_000)
    n_per_decade = 10
    n_decades = end - start
    n_points = int(n_per_decade * n_decades + 0.5)
    for i in range(n_points + 1):
        val = 10 ** (start + i * (end - start) / n_points)
        steps.add(round(val))
    return sorted(steps)


LOG_CHECKPOINT_STEPS = _log_checkpoint_schedule()
LATEST_EVERY = 25000


def singh_initialize(config, n_labels, device):
    t = config["training"]
    torch.set_num_threads(t.get("threads", 2))
    torch.use_deterministic_algorithms(t.get("deterministic", False))
    torch.backends.cudnn.benchmark = False
    seed = config["seeds"]["initialization"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = SinghClassifier(config["model"], n_labels).to(device)
    bundle = build_singh_optimizers(model, config["optimizer"])
    return model, bundle


def _load_features(config, device):
    feat_dir = Path(config["dataset"]["root"])
    feat_path = feat_dir / "features.npy"
    meta_path = feat_dir / "features_meta.json"
    if not feat_path.exists():
        raise FileNotFoundError(f"Features not found at {feat_path}; run extract-features first")
    meta = json.loads(meta_path.read_text())
    if file_hash(feat_path) != meta["features_sha256"]:
        raise ValueError("Feature file checksum mismatch")
    features = np.load(feat_path, mmap_mode="r")
    features_tensor = torch.from_numpy(np.array(features)).to(device)
    return features_tensor, meta


def singh_train(config, resume=None, run_dir=None):
    config = validate(copy.deepcopy(config))
    t = config["training"]
    device = torch.device(t["device"])
    data = Dataset(config["dataset"])

    features_tensor, feat_meta = _load_features(config, device)

    eval_seed = config["seeds"]["evaluation"]
    eval_count = config["evaluation"]["episodes"]
    bank_split = "drawer" if data.has_drawer_split else "val"
    bank_file = singh_bank_path(data, bank_split, eval_seed, eval_count)
    singh_bank, bank_hash = load_singh_bank(bank_file, data)

    directory = Path(run_dir) if run_dir else run_directory(config)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / ".lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Run is already active") from exc
        if (directory / "config.json").exists() and resume is None:
            raise FileExistsError(f"Run already exists; explicitly resume: {directory}")
        return _singh_train(config, data, features_tensor, singh_bank, bank_hash, directory, resume, device)


def _singh_train(config, data, features_tensor, singh_bank, bank_hash, directory, resume, device):
    t = config["training"]
    n_labels = data.n_labels
    model, bundle = singh_initialize(config, n_labels, device)
    # Subgroup freezes split the control optimizer's param_groups; do it before any resume load so the
    # saved optimizer state (two control groups) matches the optimizer it is loaded into.
    freeze = t.get("freeze")
    subgroup_frozen = None
    if freeze and freeze["group"] not in ("control", "treatment"):
        subgroup_frozen = _setup_subgroup_freeze(bundle, model, freeze["group"])

    train_exemplar_ids = data.drawer_exemplars["train"] if data.drawer_exemplars else None
    sampler = SinghSampler(features_tensor, data.classes["train"], data.labels, data.T, device, train_exemplar_ids)
    gen = torch.Generator(device=device)
    gen.manual_seed(config["seeds"]["data"])

    eval_banks = {}
    for mode, records in singh_bank["banks"].items():
        eval_banks[mode] = SinghEvalBank(records, features_tensor, data.T, device)

    hashes = {"val": bank_hash}

    step = 0
    if resume:
        state = load_checkpoint(resume)
        if config_identity(state["resolved_config"]) != config_identity(config):
            raise ValueError("Resume configuration differs; only max_steps may change")
        if state["dataset_split_hash"] != data.split_hash:
            raise ValueError("Resume data hashes differ")
        if state["parameter_group_manifest"] != bundle.manifest:
            raise ValueError("Resume optimizer groups differ")
        model.load_state_dict(state["model_state"])
        bundle.load_state_dict(state["optimizer_states"])
        restore_rng(state["RNG_states"])
        if "sampler_generator_state" in state:
            gen.set_state(state["sampler_generator_state"].cpu())
        step = state["global_step"]
        if t["max_steps"] < step:
            raise ValueError("Resume horizon cannot precede the checkpoint step")
        superseded = directory / "superseded" / str(time.time_ns())
        for path in (directory / "checkpoints").glob("step_*.pt"):
            if int(path.stem.split("_")[1]) > step:
                superseded.mkdir(parents=True, exist_ok=True)
                path.rename(superseded / path.name)
        for name in ("train.jsonl", "validation.jsonl"):
            trim_log(directory / name, step)

    atomic_json(directory / "config.json", config)
    atomic_json(directory / "parameter_groups.json", bundle.manifest)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = git.stdout.strip() if git.returncode == 0 else None
    sources = Path(__file__).resolve().parents[1]
    source_hash = digest({str(p.relative_to(sources)): p.read_text() for p in sorted(sources.rglob("*.py"))})
    provenance = dict(
        git_commit=commit,
        source_hash=source_hash,
        torch_version=torch.__version__,
        device=t["device"],
        precision=t["precision"],
        dataset_split_hash=data.split_hash,
        evaluation_bank_hashes=hashes,
    )
    atomic_json(directory / "provenance.json", provenance)

    log_steps = set(LOG_CHECKPOINT_STEPS)
    batch_size = t["batch_size"]
    max_steps = t["max_steps"]
    log_every = t.get("log_every", 1000)
    eval_every_seqs = t.get("eval_every_sequences", 100000)
    eval_every_steps = max(1, eval_every_seqs // batch_size) if eval_every_seqs else 0

    def checkpoint(step_num, is_latest=False):
        name = "latest" if is_latest else f"step_{step_num:06d}"
        save_checkpoint(
            directory / "checkpoints" / f"{name}.pt",
            dict(
                model_state=model.state_dict(),
                optimizer_states=bundle.state_dict(),
                global_step=step_num,
                resolved_config=config,
                initialization_seed=config["seeds"]["initialization"],
                training_data_seed=config["seeds"]["data"],
                evaluation_seed=config["seeds"]["evaluation"],
                RNG_states=rng_state(),
                sampler_generator_state=gen.get_state(),
                parameter_group_manifest=bundle.manifest,
                **provenance,
            ),
        )

    def run_eval(step_num):
        metrics = evaluate_singh(model, eval_banks, config["evaluation"]["batch_size"])
        append_json(directory / "validation.jsonl", dict(step=step_num, metrics=metrics))
        return metrics

    if not resume:
        checkpoint(0)

    start_time = time.monotonic()
    accum_loss = torch.tensor(0.0, device=device)
    accum_count = 0

    # Optional causal intervention: freeze one parameter group from a given step on, by setting its LR to 0.
    # training.freeze = {"group": "control" | "treatment" | "ctl_*", "at_step": N}. Re-applied every step so resume is safe.
    freeze_groups = None  # list of param_group dicts whose lr should be zeroed
    if freeze:
        fg = freeze["group"]
        if fg in ("control", "treatment"):
            opt = bundle.optimizers[0 if fg == "treatment" else 1]
            freeze_groups = opt.param_groups
        else:
            # load_state_dict replaces param_group dicts, so look the frozen group up again by position.
            freeze_groups = [bundle.optimizers[1].param_groups[-1]]
            assert set(map(id, freeze_groups[0]["params"])) == set(map(id, subgroup_frozen[0]["params"]))

    while step < max_steps:
        model.train()
        if freeze_groups is not None and step >= freeze["at_step"]:
            for group in freeze_groups:
                group["lr"] = 0.0
        bundle.zero_grad()
        features, ctx_labels, targets = sampler.sample_batch(batch_size, t["p_bursty"], gen)
        logits = model(features, ctx_labels)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        bundle.step()
        step += 1

        accum_loss = accum_loss + loss.detach()
        accum_count += 1

        should_log = step % log_every == 0 or step == max_steps
        if should_log:
            avg_loss_val = (accum_loss / accum_count).item()
            if not math.isfinite(avg_loss_val):
                append_json(directory / "train.jsonl", dict(
                    step=step, loss=float("nan"), diverged=True,
                ))
                atomic_json(directory / "status.json", dict(
                    status="diverged", step=step,
                    message=f"Nonfinite loss at log interval ending step {step}",
                ))
                raise SinghDivergedError(step, directory)
            now = time.monotonic()
            elapsed = now - start_time
            steps_per_sec = step / elapsed if elapsed > 0 else 0
            lrs = [o.param_groups[0]["lr"] for o in bundle.optimizers]
            row = dict(
                step=step,
                loss=avg_loss_val,
                treatment_lr=lrs[0],
                control_lr=lrs[1],
                elapsed_seconds=elapsed,
                steps_per_sec=steps_per_sec,
            )
            append_json(directory / "train.jsonl", row)
            print(
                f"step={step} loss={avg_loss_val:.4f} steps/s={steps_per_sec:.1f} elapsed={elapsed:.1f}s",
                flush=True,
            )
            accum_loss = torch.tensor(0.0, device=device)
            accum_count = 0

        if eval_every_steps and (step % eval_every_steps == 0):
            run_eval(step)

        if step in log_steps:
            checkpoint(step)

        if step % LATEST_EVERY == 0:
            checkpoint(step, is_latest=True)

    if step not in log_steps:
        checkpoint(step)
    if not eval_every_steps or step % eval_every_steps != 0:
        run_eval(step)

    return directory
