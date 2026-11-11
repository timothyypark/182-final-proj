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
    seed = config["seeds"]["evaluation" if split == "val" else "test"]
    bank, bank_hash = load_bank(bank_path(data, split, seed, config["evaluation"]["episodes"]), data)
    if bank_hash != state["evaluation_bank_hashes"][split]:
        raise ValueError("Checkpoint bank mismatch")
    # Portable independent evaluation is FP32 on CPU, regardless of training device.
    model = Classifier(config["model"], data.n_labels)
    model.load_state_dict(state["model_state"])
    metrics = evaluate(model, data, bank, config["evaluation"]["batch_size"])
    result = dict(step=state["global_step"], split=split, bank_hash=bank_hash, metrics=metrics)
    atomic_json(directory / "evaluation" / f"{Path(filename).stem}_{split}.json", result)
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
    p = commands.add_parser("plot")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--output", default="reports/phase1")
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
            for split, seed in [("val", config["seeds"]["evaluation"]), ("test", config["seeds"]["test"])]:
                print(make_bank(data, split, seed, config["evaluation"]["episodes"]))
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


if __name__ == "__main__":
    main()
