"""Known-answer scoring and leakage checks; no training or optimizer calls."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

spec = importlib.util.spec_from_file_location(
    "paired_probe", Path(__file__).parents[1] / "scripts/paired_label_probe.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_categories_margins_and_ties():
    records = [dict(target=10, memorized_target=m, candidate_labels=[10, 20]) for m in (10, 30, 30, 30)]
    z = torch.zeros(4, 7712)
    z[0, 10] = 3
    z[1, 10] = 4
    z[1, 30] = 2
    z[1, 20] = 1
    z[2, 30] = 5
    z[2, 10] = 2
    z[2, 20] = 3
    z[3, 500] = 10
    rows = probe.score_logits(z, records)
    assert [r["category"] for r in rows] == ["joint", "context", "canonical", "other"]
    assert rows[0]["margin_context_vs_canonical"] is None
    assert rows[1]["margin_context_vs_prompt"] == 3
    assert rows[1]["margin_context_vs_canonical"] == 2
    assert rows[2]["margin_context_vs_canonical"] == -3
    assert [r["two_choice_correct"] for r in rows] == [True, True, False, True]


def test_pairing_heldout_drawings_and_counterbalance():
    # Structural fixture only, never reported as empirical model results.
    data = SimpleNamespace(
        has_drawer_split=True,
        n_labels=7712,
        T=8,
        _base_arrays={"train": np.arange(964)},
        labels={i: i for i in range(7712)},
        drawer_exemplars={
            "train": {i: list(range(14)) for i in range(964)},
            "val": {i: list(range(14, 20)) for i in range(964)},
        },
    )
    banks = probe.paired_records(data, 16, 123)
    assert banks == probe.paired_records(data, 16, 123)
    for a, s, r in zip(banks["agree"], banks["swap"], banks["remap"]):
        assert a["class_ids"] == s["class_ids"] == r["class_ids"]
        assert a["exemplar_ids"] == s["exemplar_ids"] == r["exemplar_ids"]
        assert all(e >= 14 for e in a["exemplar_ids"])
        qi = a["class_ids"][:2].index(a["class_ids"][2])
        assert a["exemplar_ids"][qi] != a["exemplar_ids"][2]
        assert a["class_ids"][0] // 8 != a["class_ids"][1] // 8
        assert a["target"] == a["memorized_target"]
        assert s["target"] != s["memorized_target"]
        assert set(r["context_labels"]).isdisjoint(a["context_labels"])
        assert len(set(r["context_labels"])) == 2
    for p in range(16):
        rows = [r for r in banks["remap"] if r["pair_id"] == p]
        assert len(rows) == 8
        assert sum(r["class_ids"][0] == r["class_ids"][2] for r in rows) == 4
        assert sum(r["assignment"] == 0 for r in rows) == 4


def test_source_guard_rejects_modified_reference(monkeypatch):
    import subprocess
    import pytest

    calls = []

    def run(command, check):
        assert check
        calls.append(command)
        if command[1] == "diff":
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(probe.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        probe.verify_pinned_source()
    assert calls[0] == ["git", "merge-base", "--is-ancestor", probe.BASE, "HEAD"]
    assert calls[1][-3:] == ["--", "src", str(probe.RUN)]
