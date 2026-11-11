import copy

import pytest
import torch

from icl_dynamics.cli import eval_checkpoint
from icl_dynamics.data.eval_banks import load_bank, bank_path
from icl_dynamics.evaluation.metrics import batch_metrics
from icl_dynamics.evaluation.runner import evaluate
from icl_dynamics.models.classifier import Classifier


def test_known_answers():
    logits = torch.tensor([[0.0, 4.0, 5.0], [3.0, 1.0, 0.0]])
    targets = torch.tensor([1, 0])
    candidates = torch.tensor([[0, 1], [0, 1]])
    result = batch_metrics(logits, targets, candidates, torch.tensor([2, 1]))
    assert result["full_accuracy"] == 1
    assert result["restricted_accuracy"] == 2
    assert result["memorized_accuracy"] == 1
    assert abs(result["candidate_probability_mass"] - logits.softmax(-1)[:, :2].sum().item()) < 1e-6


def test_evaluation_is_read_only(data, config):
    model = Classifier(config["model"], data.n_labels).train()
    before = copy.deepcopy(model.state_dict())
    bank, _ = load_bank(bank_path(data, "val", 31415, 16), data)
    for key in bank["banks"]:
        bank["banks"][key] = bank["banks"][key][:2]
    result = evaluate(model, data, bank, batch_size=2)
    assert set(result) == {"heldout_icl", "familiar_icl", "iwl", "override", "no_context", "no_context_iwl"}
    assert model.training
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert all(r["episodes"] == 2 for r in result.values())


def test_test_split_gate():
    with pytest.raises(ValueError, match="protocol"):
        eval_checkpoint("/nonexistent", "step_000001", "test")


def test_episode_known_answer_oracles(data):
    from icl_dynamics.data.episodes import (
        sample_icl_episode,
        sample_context_override_episode,
        sample_no_support_episode,
        rng_for,
    )

    for sampler in (sample_icl_episode, sample_context_override_episode, sample_no_support_episode):
        for i in range(20):
            record = sampler(data, rng_for(42, 0, i))
            if sampler is sample_no_support_episode:
                assert record["target"] == data.labels[record["class_ids"][-1]]
                assert record["context_labels"] == [data.labels[c] for c in record["class_ids"][:8]]
            else:
                mapping = dict(zip(record["class_ids"][:8], record["context_labels"]))
                assert mapping[record["class_ids"][-1]] == record["target"]
                assert len(set(mapping.values())) == 2
