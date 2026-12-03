"""Python-based launcher for Singh-style experiments across multiple GPUs.

Replaces the bash launcher with proper run-state detection (complete/partial/
diverged/absent) and correct resume of partial runs.
"""

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from .config import load_config, merge, validate
from .training.tracking import run_directory
from .training.singh_runner import DIVERGED_EXIT_CODE
from .cli import _run_status


OPTIMIZERS = ["adamw", "sgd_momentum", "muon"]
EXPERIMENTS = ["singh_bursty100", "singh_bursty50"]
EXTRA_EXPERIMENTS = ["singh4l_bursty100", "singh4l_bursty50", "drawer_bursty50"]  # jobs-file stage only
LR_GRIDS = {
    # Extended downward after the first sweep put 4 of 6 winners at the low edge (2026-11-16).
    "adamw": [3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
    "sgd_momentum": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "muon": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
}


def _detect_gpus():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except ImportError:
        pass
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            return len([line for line in result.stdout.strip().splitlines() if line.strip()])
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return 0


def _resolve_run_dir(experiment, optimizer, lr, seed, control_lr=None, freeze=None):
    config = load_config(f"configs/experiments/{experiment}.yaml")
    config = merge(config, load_config(f"configs/optimizers/{optimizer}.yaml"))
    config["optimizer"]["lr"] = lr
    if control_lr is not None:
        config["optimizer"]["control"]["lr"] = control_lr
    if freeze is not None:
        # Must match singh-train --freeze-group/--freeze-at-step so the run dir hash agrees.
        config["training"]["freeze"] = {"group": freeze["group"], "at_step": int(freeze["at_step"])}
    config["seeds"]["initialization"] = config["seeds"]["data"] = seed
    config = validate(config)
    return run_directory(config), config["training"]["max_steps"]


def _latest_checkpoint(run_dir):
    ckpt_dir = Path(run_dir) / "checkpoints"
    if not ckpt_dir.exists():
        return None
    latest = ckpt_dir / "latest.pt"
    if latest.exists():
        return latest
    step_ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    return step_ckpts[-1] if step_ckpts else None


def _decide_action(run_dir, max_steps):
    """Return (action, detail) for a job's run directory."""
    status = _run_status(run_dir)
    if status == "complete":
        return "skip", "complete"
    if status == "diverged":
        return "skip", "diverged"
    if status == "partial":
        ckpt = _latest_checkpoint(run_dir)
        if ckpt:
            return "resume", f"from {ckpt.name}"
        return "train", "partial but no checkpoint"
    return "train", "new"


def _build_sweep_jobs(seed=100):
    jobs = []
    for exp in EXPERIMENTS:
        for opt in OPTIMIZERS:
            for lr in LR_GRIDS[opt]:
                run_dir, max_steps = _resolve_run_dir(exp, opt, lr, seed)
                jobs.append(dict(
                    experiment=exp, optimizer=opt, lr=lr, seed=seed,
                    run_dir=run_dir, max_steps=max_steps,
                ))
    return jobs


def _build_final_jobs(selection_path, seeds=(0, 1, 2)):
    sel = json.loads(Path(selection_path).read_text())
    sel_map = {}
    for entry in sel:
        sel_map[(entry["optimizer"], entry["p_bursty"])] = entry.get("selected_lr")

    missing = []
    for opt in OPTIMIZERS:
        for pb in [1.0, 0.5]:
            lr = sel_map.get((opt, pb))
            if lr is None:
                missing.append(f"{opt} p_bursty={pb}")
    if missing:
        print("ERROR: Missing LR selections:", flush=True)
        for m in missing:
            print(f"  {m}", flush=True)
        sys.exit(1)

    jobs = []
    for seed in seeds:
        for exp in EXPERIMENTS:
            pb = 1.0 if "bursty100" in exp else 0.5
            for opt in OPTIMIZERS:
                lr = sel_map[(opt, pb)]
                run_dir, max_steps = _resolve_run_dir(exp, opt, lr, seed)
                jobs.append(dict(
                    experiment=exp, optimizer=opt, lr=lr, seed=seed,
                    run_dir=run_dir, max_steps=max_steps,
                ))
    return jobs


def _build_file_jobs(jobs_file):
    """Explicit job list, launched in file order:
    [{experiment, optimizer, lr, seed, control_lr?, freeze?: {group, at_step}}, ...]."""
    jobs = []
    for spec in json.loads(Path(jobs_file).read_text()):
        if spec["experiment"] not in EXPERIMENTS + EXTRA_EXPERIMENTS or spec["optimizer"] not in OPTIMIZERS:
            sys.exit(f"ERROR: bad job spec {spec}")
        control_lr = float(spec["control_lr"]) if "control_lr" in spec else None
        freeze = spec.get("freeze")
        _VALID_FREEZE_GROUPS = ("control", "treatment",
                                "ctl_proj", "ctl_labelemb", "ctl_head", "ctl_normpos", "ctl_tables")
        if freeze is not None and freeze.get("group") not in _VALID_FREEZE_GROUPS:
            sys.exit(f"ERROR: bad freeze group in {spec}")
        run_dir, max_steps = _resolve_run_dir(spec["experiment"], spec["optimizer"], float(spec["lr"]),
                                               int(spec["seed"]), control_lr=control_lr, freeze=freeze)
        job = dict(experiment=spec["experiment"], optimizer=spec["optimizer"], lr=float(spec["lr"]),
                   seed=int(spec["seed"]), run_dir=run_dir, max_steps=max_steps)
        if control_lr is not None:
            job["control_lr"] = control_lr
        if freeze is not None:
            job["freeze"] = {"group": freeze["group"], "at_step": int(freeze["at_step"])}
        jobs.append(job)
    return jobs


def _job_command(job, action):
    base = [
        sys.executable, "-m", "icl_dynamics.cli",
    ]
    if action == "resume":
        return base + [
            "singh-resume",
            "--run-dir", str(job["run_dir"]),
            "--max-steps", str(job["max_steps"]),
        ]
    cmd = base + [
        "singh-train",
        "--config", f"configs/experiments/{job['experiment']}.yaml",
        "--optimizer", job["optimizer"],
        "--lr", str(job["lr"]),
        "--seed", str(job["seed"]),
        "--device", "cuda",
    ]
    if "control_lr" in job:
        cmd += ["--control-lr", str(job["control_lr"])]
    if "freeze" in job:
        cmd += ["--freeze-group", job["freeze"]["group"], "--freeze-at-step", str(job["freeze"]["at_step"])]
    return cmd


def _job_label(job):
    label = f"{job['experiment']}_{job['optimizer']}_lr{job['lr']}_s{job['seed']}"
    if "control_lr" in job:
        label += f"_clr{job['control_lr']}"
    if "freeze" in job:
        label += f"_freeze-{job['freeze']['group']}@{job['freeze']['at_step']}"
    return label


def run_launcher(stage, selection_json=None, jobs_file=None, n_gpus=None, jobs_per_gpu=6,
                 dry_run=False, log_dir=None):
    if n_gpus is None:
        n_gpus = _detect_gpus()
        if n_gpus == 0 and not dry_run:
            print("ERROR: No GPUs detected. Use --gpus N.", flush=True)
            sys.exit(1)
    if n_gpus == 0:
        n_gpus = 1  # dry-run on CPU machine

    total_slots = n_gpus * jobs_per_gpu
    print(f"GPUs: {n_gpus} | Jobs per GPU: {jobs_per_gpu} | Total slots: {total_slots}", flush=True)

    if stage == "sweep":
        jobs = _build_sweep_jobs()
    elif stage == "final":
        if not selection_json:
            print("ERROR: --selection-json required for final stage", flush=True)
            sys.exit(1)
        jobs = _build_final_jobs(selection_json)
    elif stage == "jobs":
        if not jobs_file:
            print("ERROR: --jobs-file required for jobs stage", flush=True)
            sys.exit(1)
        jobs = _build_file_jobs(jobs_file)
    else:
        print(f"ERROR: Unknown stage '{stage}'", flush=True)
        sys.exit(1)

    if log_dir is None:
        log_dir = Path("logs") / f"singh_{time.strftime('%Y%m%d_%H%M%S')}"
    else:
        log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    plan = []
    for job in jobs:
        action, detail = _decide_action(job["run_dir"], job["max_steps"])
        plan.append((job, action, detail))

    if dry_run:
        gpu_idx = 0
        for job, action, detail in plan:
            label = _job_label(job)
            gpu = gpu_idx % n_gpus
            gpu_idx += 1
            print(f"[GPU {gpu}] {action:>7s}  {label}  ({detail})", flush=True)
        counts = defaultdict(int)
        for _, action, _ in plan:
            counts[action] += 1
        print(f"\nSummary: {dict(counts)}", flush=True)
        return plan

    gpu_load = [0] * n_gpus
    active = []  # (proc, job, action, gpu_idx, log_path)
    results = []  # (job, action, outcome)

    def pick_gpu():
        return min(range(n_gpus), key=lambda i: gpu_load[i])

    def poll():
        still_active = []
        for proc, job, action, gpu, lp in active:
            ret = proc.poll()
            if ret is None:
                still_active.append((proc, job, action, gpu, lp))
            else:
                gpu_load[gpu] -= 1
                label = _job_label(job)
                if ret == 0:
                    outcome = "done"
                elif ret == DIVERGED_EXIT_CODE:
                    outcome = "diverged"
                else:
                    outcome = "failed"
                results.append((job, action, outcome))
                print(f"  [{outcome}] {label} (exit {ret})", flush=True)
        active.clear()
        active.extend(still_active)

    to_launch = [(j, a, d) for j, a, d in plan if a in ("train", "resume")]
    skipped = [(j, a, d) for j, a, d in plan if a == "skip"]
    for job, action, detail in skipped:
        results.append((job, "skip", detail))
        print(f"  [skip] {_job_label(job)} ({detail})", flush=True)

    for job, action, detail in to_launch:
        while sum(1 for _ in active) >= total_slots:
            poll()
            if len(active) >= total_slots:
                time.sleep(0.5)

        poll()
        gpu = pick_gpu()
        gpu_load[gpu] += 1
        label = _job_label(job)
        lp = log_dir / f"{label}.log"

        cmd = _job_command(job, action)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"

        print(f">>> [GPU {gpu}] {action} {label}", flush=True)
        log_fh = open(lp, "w")
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        active.append((proc, job, action, gpu, lp))

    while active:
        poll()
        if active:
            time.sleep(1.0)

    counts = defaultdict(int)
    for _, _, outcome in results:
        counts[outcome] += 1
    print(f"\n=== Summary: {dict(counts)} ===", flush=True)

    any_failed = any(o == "failed" for _, _, o in results)
    if any_failed:
        sys.exit(1)
    return plan
