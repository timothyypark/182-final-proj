import copy
import fcntl
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from icl_dynamics.config import digest, validate
from icl_dynamics.data.omniglot import Dataset, atomic_json
from icl_dynamics.data.episodes import materialize, training_records
from icl_dynamics.data.eval_banks import bank_path, load_bank
from icl_dynamics.models.classifier import Classifier
from icl_dynamics.optim.factory import build_optimizers
from icl_dynamics.optim.schedules import build_schedulers
from icl_dynamics.evaluation.runner import evaluate
from .checkpoints import load_checkpoint, save_checkpoint, rng_state, restore_rng
from .tracking import run_directory, append_json, config_identity, trim_log


def initialize(config, n_labels):
    t = config["training"]
    torch.set_num_threads(t["threads"])
    torch.use_deterministic_algorithms(t["deterministic"])
    torch.backends.cudnn.benchmark = False
    seed = config["seeds"]["initialization"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(t["device"])
    if t["precision"] == "fp16" and device.type != "cuda":
        raise ValueError("fp16 training requires CUDA; use fp32 or bf16 on CPU")
    model = Classifier(config["model"], n_labels).to(device)
    bundle = build_optimizers(model, config["optimizer"])
    schedulers = build_schedulers(bundle, t)
    scaler = torch.amp.GradScaler("cuda", enabled=t["precision"] == "fp16")
    return model, bundle, schedulers, scaler


def train(config, resume=None, run_dir=None):
    config = validate(copy.deepcopy(config))
    data = Dataset(config["dataset"])
    banks, hashes = {}, {}
    for split, seed in [("val", config["seeds"]["evaluation"]), ("test", config["seeds"]["test"])]:
        banks[split], hashes[split] = load_bank(
            bank_path(data, split, seed, config["evaluation"]["episodes"]), data
        )
    directory = Path(run_dir) if run_dir else run_directory(config)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / ".lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Run is already active") from exc
        if (directory / "config.json").exists() and resume is None:
            raise FileExistsError(f"Run already exists; explicitly resume: {directory}")
        return _train(config, data, banks, hashes, directory, resume)


def _train(config, data, banks, hashes, directory, resume):
    t = config["training"]
    model, bundle, schedulers, scaler = initialize(config, data.n_labels)
    step = 0
    if resume:
        state = load_checkpoint(resume)
        if config_identity(state["resolved_config"]) != config_identity(config):
            raise ValueError("Resume configuration differs; only max_steps may change")
        if state["dataset_split_hash"] != data.split_hash or state["evaluation_bank_hashes"] != hashes:
            raise ValueError("Resume data/evaluation hashes differ")
        if state["parameter_group_manifest"] != bundle.manifest:
            raise ValueError("Resume optimizer groups differ")
        model.load_state_dict(state["model_state"])
        bundle.load_state_dict(state["optimizer_states"])
        for scheduler, saved in zip(schedulers, state["scheduler_states"]):
            scheduler.load_state_dict(saved)
        scaler.load_state_dict(state["mixed_precision_scaler_state"])
        restore_rng(state["RNG_states"])
        step = state["global_step"]
        if t["max_steps"] < step:
            raise ValueError("Resume horizon cannot precede the checkpoint step")
        # Keep later artifacts recoverable, but exclude them from latest-checkpoint discovery.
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

    def checkpoint():
        save_checkpoint(
            directory / "checkpoints" / f"step_{step:06d}.pt",
            dict(
                model_state=model.state_dict(),
                optimizer_states=bundle.state_dict(),
                scheduler_states=[s.state_dict() for s in schedulers],
                mixed_precision_scaler_state=scaler.state_dict(),
                global_step=step,
                resolved_config=config,
                initialization_seed=config["seeds"]["initialization"],
                training_data_seed=config["seeds"]["data"],
                evaluation_seed=config["seeds"]["evaluation"],
                RNG_states=rng_state(),
                parameter_group_manifest=bundle.manifest,
                **provenance,
            ),
        )

    if not resume:
        checkpoint()
    start_time = time.monotonic()
    while step < t["max_steps"]:
        model.train()
        bundle.zero_grad()
        losses = []
        for micro in range(t["accumulation_steps"]):
            records = training_records(
                data,
                config["seeds"]["data"],
                step,
                t["batch_size"],
                t["p_bursty"],
                offset=micro * t["batch_size"],
                nonbursty=t["nonbursty"],
            )
            batch = materialize(data, records, t["device"])
            with torch.autocast(
                torch.device(t["device"]).type,
                enabled=t["precision"] != "fp32",
                dtype=torch.float16 if t["precision"] == "fp16" else torch.bfloat16,
            ):
                loss = F.cross_entropy(model(batch.images, batch.context_labels), batch.targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            scaler.scale(loss / t["accumulation_steps"]).backward()
            losses.append(loss.detach().item())
        if scaler.is_enabled():
            for optimizer in bundle.optimizers:
                scaler.unscale_(optimizer)
        # Fail before either optimizer changes weights: never partly update a bundle.
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), t["gradient_clip_norm"], error_if_nonfinite=True
        )
        lrs = [o.param_groups[0]["lr"] for o in bundle.optimizers]
        if scaler.is_enabled():
            for optimizer in bundle.optimizers:
                scaler.step(optimizer)
            scaler.update()
        else:
            bundle.step()
        for scheduler in schedulers:
            scheduler.step()
        step += 1
        if step % t["log_every"] == 0 or step == t["max_steps"]:
            row = dict(
                step=step,
                loss=sum(losses) / len(losses),
                gradient_norm=float(norm),
                treatment_lr=lrs[0],
                control_lr=lrs[1],
                elapsed_seconds=time.monotonic() - start_time,
            )
            append_json(directory / "train.jsonl", row)
            print(f"step={step} loss={row['loss']:.4f} elapsed={row['elapsed_seconds']:.1f}s", flush=True)
        if t["eval_every"] and step % t["eval_every"] == 0:
            metrics = evaluate(model, data, banks["val"], config["evaluation"]["batch_size"], t["device"])
            append_json(directory / "validation.jsonl", dict(step=step, metrics=metrics))
        if step in t["checkpoint_early"] or (t["checkpoint_every"] and step % t["checkpoint_every"] == 0):
            checkpoint()
    checkpoint()
    return directory
