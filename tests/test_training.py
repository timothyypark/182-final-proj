import copy
import json

import numpy as np
import pytest
import torch

from icl_dynamics.config import load_config, merge
from icl_dynamics.cli import eval_checkpoint, main
from icl_dynamics.training.runner import train
from icl_dynamics.training.checkpoints import load_checkpoint
from icl_dynamics.analysis.plots import plot_runs


def assert_identical(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_identical(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_identical(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("optimizer", ["adamw", "sgd_momentum", "muon"])
def test_crash_resume_exact(config, tmp_path, optimizer):
    config = merge(config, load_config(f"configs/optimizers/{optimizer}.yaml"))
    config["model"]["dropout"] = 0.1
    config["training"].update(
        max_steps=6, accumulation_steps=2, checkpoint_every=2, eval_every=2, log_every=1
    )
    continuous = train(config, run_dir=tmp_path / "continuous")
    partial = copy.deepcopy(config)
    partial["training"]["max_steps"] = 3
    interrupted = train(partial, run_dir=tmp_path / "interrupted")
    # Simulate a crash after update 3 with only update 2 restored; discard metrics ahead of checkpoint.
    resumed = train(config, resume=interrupted / "checkpoints/step_000002.pt", run_dir=interrupted)
    a, b = [load_checkpoint(p / "checkpoints/step_000006.pt") for p in (continuous, resumed)]
    for key in (
        "model_state",
        "optimizer_states",
        "scheduler_states",
        "RNG_states",
        "mixed_precision_scaler_state",
    ):
        assert_identical(a[key], b[key])
    log = [json.loads(line) for line in (resumed / "train.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == list(range(1, 7))
    assert eval_checkpoint(resumed, "step_000006", "val")["step"] == 6
    assert plot_runs(tmp_path, tmp_path / "plots").exists()
    with pytest.raises(FileExistsError):
        train(config, run_dir=interrupted)


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", ["adamw", "sgd_momentum", "muon"])
def test_1000_steps_real_model(config, tmp_path, optimizer):
    config = merge(config, load_config(f"configs/optimizers/{optimizer}.yaml"))
    directory = train(config, run_dir=tmp_path / optimizer)
    checkpoint = load_checkpoint(directory / "checkpoints/step_001000.pt")
    assert checkpoint["global_step"] == 1000
    assert (directory / "checkpoints/step_000100.pt").exists()
    assert len((directory / "validation.jsonl").read_text().splitlines()) == 2
    assert eval_checkpoint(directory, "step_001000", "val")["step"] == 1000
    assert plot_runs(tmp_path, tmp_path / "plots").exists()


def test_sweep_matrix(capsys):
    main(["sweep", "--dry-run"])
    directories = capsys.readouterr().out.splitlines()
    assert len(directories) == len(set(directories)) == 18


def test_tuning_budget(capsys):
    main(["tune", "--dry-run"])
    assert len(capsys.readouterr().out.splitlines()) == 9
    with pytest.raises(ValueError, match="same number"):
        main(["tune", "--dry-run", "--adamw-lrs", ".001"])


@pytest.mark.parametrize("optimizer", ["adamw", "sgd_momentum", "muon"])
def test_bf16_smoke(config, tmp_path, optimizer):
    config = merge(config, load_config(f"configs/optimizers/{optimizer}.yaml"))
    config["training"].update(max_steps=2, precision="bf16", eval_every=0)
    directory = train(config, run_dir=tmp_path / optimizer)
    state = load_checkpoint(directory / "checkpoints/step_000002.pt")
    assert state["global_step"] == 2
    assert all(torch.isfinite(t).all() for t in state["model_state"].values())


def test_schedule_and_resume_mismatch(config, data, tmp_path):
    from icl_dynamics.training.runner import initialize

    model, bundle, schedulers, scaler = initialize(config, data.n_labels)
    assert bundle.optimizers[0].param_groups[0]["lr"] == pytest.approx(config["optimizer"]["lr"] / 10)
    for _ in range(9):
        bundle.step()
        for scheduler in schedulers:
            scheduler.step()
    assert bundle.optimizers[0].param_groups[0]["lr"] == pytest.approx(config["optimizer"]["lr"])
    config["training"]["max_steps"] = 1
    directory = train(config, run_dir=tmp_path / "run")
    changed = copy.deepcopy(config)
    changed["seeds"]["data"] += 1
    with pytest.raises(ValueError, match="configuration differs"):
        train(changed, resume=directory / "checkpoints/step_000001.pt", run_dir=directory)
