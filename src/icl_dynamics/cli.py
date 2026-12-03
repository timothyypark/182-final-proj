import argparse
import copy
import itertools
import json
from pathlib import Path

import torch

from .config import load_config, merge, validate
from .data.omniglot import Dataset, prepare, atomic_json
from .data.eval_banks import make_bank, bank_path, load_bank
from .models.classifier import Classifier
from .training.runner import train
from .training.checkpoints import load_checkpoint
from .training.tracking import run_directory
from .evaluation.runner import evaluate


def _is_singh(config):
    return config.get("training", {}).get("style") == "singh" or config.get("model", {}).get("style") == "singh"


def configured(args):
    config = load_config(args.config)
    if getattr(args, "optimizer", None):
        config = merge(config, load_config(Path("configs/optimizers") / (args.optimizer + ".yaml")))
    if getattr(args, "seed", None) is not None:
        config["seeds"]["initialization"] = config["seeds"]["data"] = args.seed
    for attr in ("max_steps", "batch_size", "device", "precision"):
        if getattr(args, attr, None) is not None:
            config["training"][attr] = getattr(args, attr)
    if getattr(args, "lr", None) is not None:
        config["optimizer"]["lr"] = args.lr
    return validate(config)


def eval_checkpoint(run_dir, checkpoint, split, allow_test=False):
    if split == "test" and not allow_test:
        raise ValueError("Final test requires --allow-test after protocol and hyperparameters are frozen")
    directory = Path(run_dir)
    filename = checkpoint if checkpoint.endswith(".pt") else checkpoint + ".pt"
    state = load_checkpoint(directory / "checkpoints" / filename)
    config = state["resolved_config"]
    torch.set_num_threads(config["training"]["threads"])
    data = Dataset(config["dataset"])
    if data.split_hash != state["dataset_split_hash"]:
        raise ValueError("Checkpoint split mismatch")

    if _is_singh(config):
        return _eval_singh_checkpoint(directory, filename, state, config, data)

    seed = config["seeds"]["evaluation" if split == "val" else "test"]
    bank, bank_hash = load_bank(bank_path(data, split, seed, config["evaluation"]["episodes"]), data)
    if bank_hash != state["evaluation_bank_hashes"][split]:
        raise ValueError("Checkpoint bank mismatch")
    model = Classifier(config["model"], data.n_labels)
    model.load_state_dict(state["model_state"])
    metrics = evaluate(model, data, bank, config["evaluation"]["batch_size"])
    result = dict(step=state["global_step"], split=split, bank_hash=bank_hash, metrics=metrics)
    atomic_json(directory / "evaluation" / f"{Path(filename).stem}_{split}.json", result)
    return result


def _eval_singh_checkpoint(directory, filename, state, config, data):
    from .data.singh_eval_banks import singh_bank_path, load_singh_bank
    from .data.singh_sampler import SinghEvalBank
    from .models.singh_transformer import SinghClassifier
    from .evaluation.singh_metrics import evaluate_singh
    import numpy as np

    feat_path = Path(config["dataset"]["root"]) / "features.npy"
    features_np = np.load(feat_path, mmap_mode="r")
    features_tensor = torch.from_numpy(np.array(features_np))

    seed = config["seeds"]["evaluation"]
    count = config["evaluation"]["episodes"]
    bank_file = singh_bank_path(data, "val", seed, count)
    singh_bank, bank_hash = load_singh_bank(bank_file, data)

    model = SinghClassifier(config["model"], data.n_labels)
    model.load_state_dict(state["model_state"])

    eval_banks = {}
    for mode, records in singh_bank["banks"].items():
        eval_banks[mode] = SinghEvalBank(records, features_tensor, data.T, "cpu")

    metrics = evaluate_singh(model, eval_banks, config["evaluation"]["batch_size"])
    result = dict(step=state["global_step"], split="val", bank_hash=bank_hash, metrics=metrics)
    atomic_json(directory / "evaluation" / f"{Path(filename).stem}_val.json", result)
    return result


def sweep_configs(args):
    for experiment, optimizer, seed in itertools.product(
        args.experiments.split(","), args.optimizers.split(","), map(int, args.seeds.split(","))
    ):
        config = load_config(f"configs/experiments/{experiment}.yaml")
        config = merge(config, load_config(f"configs/optimizers/{optimizer}.yaml"))
        config["seeds"]["initialization"] = config["seeds"]["data"] = seed
        if args.max_steps is not None:
            config["training"]["max_steps"] = args.max_steps
        yield validate(config)


def _singh_tune(args):
    """Run LR sweep trials sequentially (single-config variant of the sweep)."""
    from .training.singh_runner import singh_train
    from .data.singh_eval_banks import make_singh_bank

    rates = {"adamw": args.adamw_lrs, "sgd_momentum": args.sgd_lrs, "muon": args.muon_lrs}
    rates = {k: list(map(float, v.split(","))) for k, v in rates.items()}
    if len({len(v) for v in rates.values()}) != 1:
        raise ValueError("Each optimizer must have the same number of learning-rate trials")

    configs = []
    for name, lrs in rates.items():
        for lr in lrs:
            config = merge(load_config(args.config), load_config(f"configs/optimizers/{name}.yaml"))
            config["experiment"] += "_tuning"
            config["optimizer"]["lr"] = lr
            config["training"]["max_steps"] = args.max_steps
            config["seeds"]["initialization"] = config["seeds"]["data"] = args.seed
            if args.device:
                config["training"]["device"] = args.device
            configs.append(validate(config))

    for config in configs:
        directory = run_directory(config)
        print(directory, flush=True)
        if args.dry_run:
            continue
        data = Dataset(config["dataset"])
        make_singh_bank(data, "val", config["seeds"]["evaluation"], config["evaluation"]["episodes"])
        checkpoints = sorted((directory / "checkpoints").glob("step_*.pt"))
        checkpoint = checkpoints[-1] if checkpoints and args.resume else None
        singh_train(config, resume=checkpoint, run_dir=directory)


def _run_status(run_dir):
    """Determine the status of a Singh run directory.

    Returns one of: "complete", "partial", "diverged", "absent", or a descriptive string.
    """
    run_dir = Path(run_dir)
    if not run_dir.exists() or not (run_dir / "config.json").exists():
        return "absent"
    status_path = run_dir / "status.json"
    if status_path.exists():
        status_data = json.loads(status_path.read_text())
        if status_data.get("status") == "diverged":
            return "diverged"
    config = json.loads((run_dir / "config.json").read_text())
    expected_steps = config["training"]["max_steps"]
    log_path = run_dir / "train.jsonl"
    if not log_path.exists():
        return "partial"
    lines = log_path.read_text().strip().splitlines()
    if not lines:
        return "partial"
    last_row = json.loads(lines[-1])
    if last_row.get("diverged"):
        return "diverged"
    if last_row["step"] >= expected_steps:
        return "complete"
    return "partial"


def _score_run(run_dir, final_window=10000):
    """Score a completed Singh run by mean training loss over the final window."""
    run_dir = Path(run_dir)
    status = _run_status(run_dir)
    if status == "diverged":
        return None, "diverged"
    if status == "absent":
        return None, "absent"
    if status == "partial":
        config = json.loads((run_dir / "config.json").read_text())
        log_path = run_dir / "train.jsonl"
        lines = log_path.read_text().strip().splitlines() if log_path.exists() else []
        max_step = json.loads(lines[-1])["step"] if lines else 0
        return None, f"incomplete ({max_step}/{config['training']['max_steps']} steps)"
    log_path = run_dir / "train.jsonl"
    lines = log_path.read_text().strip().splitlines()
    rows = [json.loads(line) for line in lines]
    config = json.loads((run_dir / "config.json").read_text())
    expected_steps = config["training"]["max_steps"]
    window_start = max(0, expected_steps - final_window)
    window_losses = [r["loss"] for r in rows if r["step"] > window_start and not r.get("diverged")]
    if not window_losses:
        return None, "no losses in final window"
    import math
    mean_loss = sum(window_losses) / len(window_losses)
    if not math.isfinite(mean_loss):
        return None, "diverged"
    return mean_loss, "ok"


def _singh_select(args):
    """Scan sweep run directories for both burstiness values and select LRs."""
    from collections import defaultdict

    runs_dir = Path(args.runs_dir)
    experiments = ["singh_bursty100", "singh_bursty50"]
    optimizers = ["adamw", "sgd_momentum", "muon"]
    seed = args.seed

    all_scores = []
    skipped = []

    for exp in experiments:
        for opt in optimizers:
            seed_dir = runs_dir / exp / "gpt_2l_64d" / opt / f"seed_{seed}"
            if not seed_dir.exists():
                skipped.append(f"{exp}/{opt}/seed_{seed}: directory not found")
                continue
            for hash_dir in sorted(seed_dir.iterdir()):
                if not hash_dir.is_dir() or hash_dir.name.startswith("."):
                    continue
                config_path = hash_dir / "config.json"
                if not config_path.exists():
                    continue
                config = json.loads(config_path.read_text())
                if config.get("model", {}).get("style") != "singh":
                    continue
                lr = config["optimizer"]["lr"]
                p_bursty = config["training"]["p_bursty"]
                mean_loss, status = _score_run(hash_dir, args.final_window)
                entry = dict(
                    optimizer=opt,
                    lr=lr,
                    p_bursty=p_bursty,
                    run_dir=str(hash_dir),
                    mean_final_loss=mean_loss,
                    status=status,
                )
                all_scores.append(entry)
                if status != "ok":
                    skipped.append(f"{exp}/{opt}/lr={lr}: {status}")

    if skipped:
        print("Skipped/incomplete runs:", flush=True)
        for s in skipped:
            print(f"  {s}", flush=True)

    groups = defaultdict(list)
    for s in all_scores:
        groups[(s["optimizer"], s["p_bursty"])].append(s)

    expected_pairs = {(opt, pb) for opt in optimizers for pb in [1.0, 0.5]}
    selection = []
    for (opt, pb) in sorted(expected_pairs):
        trials = groups.get((opt, pb), [])
        all_trials = [dict(lr=t["lr"], mean_final_loss=t["mean_final_loss"], status=t["status"])
                      for t in sorted(trials, key=lambda t: t["lr"])]
        valid = [t for t in trials if t["mean_final_loss"] is not None]
        if not valid:
            selection.append(dict(
                optimizer=opt, p_bursty=pb, selected_lr=None, edge_flag=True,
                trials=all_trials,
            ))
            print(f"  WARNING: no valid runs for {opt} p_bursty={pb}", flush=True)
            continue
        best = min(valid, key=lambda t: t["mean_final_loss"])
        lrs = sorted(t["lr"] for t in trials)
        edge = best["lr"] == lrs[0] or best["lr"] == lrs[-1]
        if edge:
            print(f"  WARNING: edge-of-grid winner for {opt} p_bursty={pb}: lr={best['lr']}", flush=True)
        selection.append(dict(
            optimizer=opt,
            p_bursty=pb,
            selected_lr=best["lr"],
            mean_final_loss=best["mean_final_loss"],
            edge_flag=edge,
            trials=[dict(lr=t["lr"], mean_final_loss=t["mean_final_loss"], status=t["status"])
                    for t in sorted(trials, key=lambda t: t["lr"])],
        ))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, selection)
    atomic_json(output.with_name("tuning_scores.json"), all_scores)
    print(f"\nSelection written to {output}")
    print(json.dumps(selection, indent=2))
    return selection


def main(argv=None):
    parser = argparse.ArgumentParser(description="Omniglot ICL versus IWL research workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-data", "make-eval-banks", "train"):
        p = commands.add_parser(name)
        p.add_argument("--config", default="configs/experiments/bursty50.yaml")
        if name == "train":
            p.add_argument("--optimizer", choices=["adamw", "sgd_momentum", "muon"])
            p.add_argument("--seed", type=int)
            p.add_argument("--max-steps", type=int)
            p.add_argument("--batch-size", type=int)
            p.add_argument("--lr", type=float)
            p.add_argument("--device")
            p.add_argument("--precision", choices=["fp32", "bf16", "fp16"])
    p = commands.add_parser("resume")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default="latest")
    p.add_argument("--max-steps", required=True, type=int)
    p = commands.add_parser("eval")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-test", action="store_true")
    p = commands.add_parser("sweep")
    p.add_argument("--experiments", default="bursty50,bursty100")
    p.add_argument("--optimizers", default="adamw,sgd_momentum,muon")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p = commands.add_parser("tune", help="Equal validation-only trial budgets for each optimizer")
    p.add_argument("--config", default="configs/experiments/bursty50.yaml")
    p.add_argument("--adamw-lrs", default="0.0001,0.0003,0.001")
    p.add_argument("--sgd-lrs", default="0.003,0.01,0.03")
    p.add_argument("--muon-lrs", default="0.005,0.02,0.05")
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    p = commands.add_parser("plot")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--output", default="reports/phase1")

    # --- Singh-style commands ---
    p = commands.add_parser("extract-features", help="Precompute frozen ResNet18 features for Omniglot")
    p.add_argument("--config", default="configs/experiments/singh_bursty100.yaml")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--limit", type=int, default=None, help="Process only N base classes (for testing)")
    p.add_argument("--weights", default="auto", help="Torchvision weight name or 'none' for random init")

    p = commands.add_parser("make-singh-banks", help="Generate Singh-style evaluation banks")
    p.add_argument("--config", default="configs/experiments/singh_bursty100.yaml")

    p = commands.add_parser("singh-train", help="Train with Singh-style precomputed features")
    p.add_argument("--config", default="configs/experiments/singh_bursty100.yaml")
    p.add_argument("--optimizer", choices=["adamw", "sgd_momentum", "muon"])
    p.add_argument("--seed", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--control-lr", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--freeze-group",
                   choices=["control", "treatment",
                            "ctl_proj", "ctl_labelemb", "ctl_head", "ctl_normpos", "ctl_tables"],
                   default=None,
                   help="freeze this parameter group (LR -> 0) from --freeze-at-step on")
    p.add_argument("--freeze-at-step", type=int, default=None)

    p = commands.add_parser("singh-resume", help="Resume a Singh-style training run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default="latest")
    p.add_argument("--max-steps", required=True, type=int)

    p = commands.add_parser("singh-tune", help="Singh-style LR sweep with loss-based selection")
    p.add_argument("--config", default="configs/experiments/singh_bursty100.yaml")
    p.add_argument("--adamw-lrs", default="3e-7,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3")
    p.add_argument("--sgd-lrs", default="1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1")
    p.add_argument("--muon-lrs", default="1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2")
    p.add_argument("--max-steps", type=int, default=625000)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)

    p = commands.add_parser("singh-select", help="Select LRs from completed sweep runs (no training)")
    p.add_argument("--runs-dir", default="runs", help="Root runs directory to scan")
    p.add_argument("--seed", type=int, default=100, help="Sweep seed to look for")
    p.add_argument("--final-window", type=int, default=10000, help="Steps in the final loss window")
    p.add_argument("--output", default="runs/singh_selection.json", help="Output selection JSON path")

    p = commands.add_parser("singh-launch", help="Launch Singh sweep/final jobs across GPUs")
    p.add_argument("stage", choices=["sweep", "final", "jobs"])
    p.add_argument("--selection-json", default=None)
    p.add_argument("--jobs-file", default=None, help="JSON list of {experiment, optimizer, lr, seed} (stage jobs)")
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument("--jobs-per-gpu", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log-dir", default=None)

    p = commands.add_parser("singh-plot", help="Singh-style ICL/IWL/CIWL dynamics plot")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--output", default="reports/singh")
    p.add_argument("--log-x", action="store_true", help="Log scale for x axis (training sequences)")

    args = parser.parse_args(argv)

    if args.command in ("prepare-data", "make-eval-banks", "train"):
        config = configured(args)
        if args.command == "prepare-data":
            data = prepare(config["dataset"])
            print(
                json.dumps(
                    dict(classes={k: len(v) for k, v in data.classes.items()}, split_hash=data.split_hash)
                )
            )
        elif args.command == "make-eval-banks":
            data = Dataset(config["dataset"])
            if _is_singh(config) and data.has_drawer_split:
                from .data.singh_eval_banks import make_singh_bank
                print(make_singh_bank(data, "drawer", config["seeds"]["evaluation"], config["evaluation"]["episodes"]))
            else:
                for split, seed in [("val", config["seeds"]["evaluation"]), ("test", config["seeds"]["test"])]:
                    if _is_singh(config):
                        from .data.singh_eval_banks import make_singh_bank
                        print(make_singh_bank(data, split, seed, config["evaluation"]["episodes"]))
                    else:
                        print(make_bank(data, split, seed, config["evaluation"]["episodes"]))
        else:
            if _is_singh(config):
                from .training.singh_runner import singh_train
                print(singh_train(config))
            else:
                print(train(config))
    elif args.command == "resume":
        directory = Path(args.run_dir)
        checkpoints = sorted((directory / "checkpoints").glob("step_*.pt"))
        checkpoint = (
            checkpoints[-1]
            if args.checkpoint == "latest"
            else directory / "checkpoints" / (args.checkpoint.removesuffix(".pt") + ".pt")
        )
        config = copy.deepcopy(load_checkpoint(checkpoint)["resolved_config"])
        config["training"]["max_steps"] = args.max_steps
        print(train(config, resume=checkpoint, run_dir=directory))
    elif args.command == "eval":
        print(
            json.dumps(eval_checkpoint(args.run_dir, args.checkpoint, args.split, args.allow_test), indent=2)
        )
    elif args.command in ("sweep", "tune"):
        if args.command == "sweep":
            configs = list(sweep_configs(args))
        else:
            config_check = load_config(args.config)
            if _is_singh(config_check):
                _singh_tune(args)
                return
            rates = {"adamw": args.adamw_lrs, "sgd_momentum": args.sgd_lrs, "muon": args.muon_lrs}
            rates = {k: list(map(float, v.split(","))) for k, v in rates.items()}
            if len({len(v) for v in rates.values()}) != 1:
                raise ValueError("Each optimizer must have the same number of learning-rate trials")
            configs = []
            for name, lrs in rates.items():
                for lr in lrs:
                    config = merge(load_config(args.config), load_config(f"configs/optimizers/{name}.yaml"))
                    if config["dataset"]["counts"][1] == 0:
                        raise ValueError("Held-out ICL tuning requires a validation-class split")
                    config["experiment"] += "_tuning"
                    config["optimizer"]["lr"] = lr
                    config["training"]["max_steps"] = args.max_steps
                    config["seeds"]["initialization"] = config["seeds"]["data"] = args.seed
                    configs.append(validate(config))
        scores = []
        for config in configs:
            directory = run_directory(config)
            print(directory, flush=True)
            if args.dry_run:
                continue
            checkpoints = sorted((directory / "checkpoints").glob("step_*.pt"))
            checkpoint = checkpoints[-1] if checkpoints and args.resume else None
            train(config, resume=checkpoint)
            if args.command == "tune":
                result = eval_checkpoint(directory, f"step_{config['training']['max_steps']:06d}", "val")
                scores.append(
                    dict(
                        optimizer=config["optimizer"]["name"],
                        lr=config["optimizer"]["lr"],
                        run_dir=str(directory),
                        score=result["metrics"]["heldout_icl"]["restricted_accuracy"],
                    )
                )
        if scores:
            atomic_json(
                Path(configs[0]["output_root"]) / configs[0]["experiment"] / "tuning_scores.json", scores
            )
    elif args.command == "plot":
        from .analysis.plots import plot_runs

        print(plot_runs(args.runs_dir, args.output))

    elif args.command == "extract-features":
        from .data.features import extract_features, WEIGHTS_NAME

        config = load_config(args.config)
        data_root = config["dataset"]["root"]
        images_path = Path(data_root) / "images.npy"
        weights = None if args.weights.lower() == "none" else (WEIGHTS_NAME if args.weights == "auto" else args.weights)
        extract_features(
            images_path,
            data_root,
            n_transforms=8,
            device=args.device,
            batch_size=args.batch_size,
            limit=args.limit,
            weights_name=weights,
        )

    elif args.command == "make-singh-banks":
        from .data.singh_eval_banks import make_singh_bank

        config = load_config(args.config)
        data = Dataset(config["dataset"])
        if data.has_drawer_split:
            print(make_singh_bank(data, "drawer", config["seeds"]["evaluation"], config["evaluation"]["episodes"]))
        else:
            for split, seed in [("val", config["seeds"]["evaluation"]), ("test", config["seeds"]["test"])]:
                print(make_singh_bank(data, split, seed, config["evaluation"]["episodes"]))

    elif args.command == "singh-train":
        from .training.singh_runner import singh_train, SinghDivergedError, DIVERGED_EXIT_CODE
        import sys

        config = load_config(args.config)
        if args.optimizer:
            config = merge(config, load_config(Path("configs/optimizers") / (args.optimizer + ".yaml")))
        if args.seed is not None:
            config["seeds"]["initialization"] = config["seeds"]["data"] = args.seed
        if args.max_steps is not None:
            config["training"]["max_steps"] = args.max_steps
        if args.batch_size is not None:
            config["training"]["batch_size"] = args.batch_size
        if args.lr is not None:
            config["optimizer"]["lr"] = args.lr
        if args.control_lr is not None:
            config["optimizer"]["control"]["lr"] = args.control_lr
        if args.device is not None:
            config["training"]["device"] = args.device
        if args.freeze_group is not None:
            if args.freeze_at_step is None:
                raise SystemExit("--freeze-group needs --freeze-at-step")
            config["training"]["freeze"] = {"group": args.freeze_group, "at_step": args.freeze_at_step}
        config = validate(config)
        try:
            print(singh_train(config))
        except SinghDivergedError as e:
            print(f"DIVERGED at step {e.step}: {e.run_dir}", flush=True)
            sys.exit(DIVERGED_EXIT_CODE)

    elif args.command == "singh-resume":
        from .training.singh_runner import singh_train, SinghDivergedError, DIVERGED_EXIT_CODE
        import sys

        directory = Path(args.run_dir)
        ckpt_dir = directory / "checkpoints"
        if args.checkpoint == "latest":
            latest = ckpt_dir / "latest.pt"
            if latest.exists():
                checkpoint = latest
            else:
                checkpoints = sorted(ckpt_dir.glob("step_*.pt"))
                checkpoint = checkpoints[-1]
        else:
            checkpoint = ckpt_dir / (args.checkpoint.removesuffix(".pt") + ".pt")
        config = copy.deepcopy(load_checkpoint(checkpoint)["resolved_config"])
        config["training"]["max_steps"] = args.max_steps
        try:
            print(singh_train(config, resume=checkpoint, run_dir=directory))
        except SinghDivergedError as e:
            print(f"DIVERGED at step {e.step}: {e.run_dir}", flush=True)
            sys.exit(DIVERGED_EXIT_CODE)

    elif args.command == "singh-tune":
        _singh_tune(args)

    elif args.command == "singh-select":
        _singh_select(args)

    elif args.command == "singh-launch":
        from .singh_launcher import run_launcher

        run_launcher(
            stage=args.stage,
            selection_json=args.selection_json,
            jobs_file=args.jobs_file,
            n_gpus=args.gpus,
            jobs_per_gpu=args.jobs_per_gpu,
            dry_run=args.dry_run,
            log_dir=args.log_dir,
        )

    elif args.command == "singh-plot":
        from .analysis.singh_plots import plot_singh_runs

        print(plot_singh_runs(args.runs_dir, args.output, log_x=args.log_x))


if __name__ == "__main__":
    main()
