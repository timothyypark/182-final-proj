from collections import Counter
import json

import numpy as np
import pytest
import torch

from icl_dynamics.data.episodes import (
    rng_for,
    sample_bursty_episode,
    sample_nonbursty_episode,
    sample_no_support_episode,
    sample_icl_episode,
    sample_context_override_episode,
    training_records,
    materialize,
)
from icl_dynamics.data.eval_banks import make_bank, load_bank
from icl_dynamics.data.splits import make_split


def test_dataset_integrity(data):
    assert data.images.shape == (1623, 20, 105, 105)
    assert data.images.dtype == np.uint8
    assert {k: len(v) for k, v in data.classes.items()} == {"train": 1055, "val": 162, "test": 406}
    assert set(data.classes["train"]).isdisjoint(data.classes["val"])
    assert set(data.classes["train"]).isdisjoint(data.classes["test"])
    assert set(data.classes["val"]).isdisjoint(data.classes["test"])
    assert set(data.labels.values()) == set(range(1055))
    records = data.manifest["records"]
    assert len(records) == 32460
    assert set(Counter(r["global_class_id"] for r in records).values()) == {20}
    for cid in range(1623):
        rows = records[cid * 20 : (cid + 1) * 20]
        assert len({r["split"] for r in rows}) == 1
        assert {r["exemplar_id"] for r in rows} == set(range(20))


def test_splits_deterministic():
    a = make_split([1055, 162, 406], 1)
    assert a == make_split([1055, 162, 406], 1)
    assert a != make_split([1055, 162, 406], 2)
    assignment, labels = make_split([1600, 0, 23], 1)
    assert Counter(assignment.values()) == {"train": 1600, "test": 23}
    assert len(labels) == 1600


@pytest.mark.parametrize(
    "sampler",
    [
        sample_bursty_episode,
        sample_nonbursty_episode,
        sample_no_support_episode,
        sample_icl_episode,
        sample_context_override_episode,
    ],
)
def test_episodes(data, sampler):
    for i in range(32):
        r = sampler(data, rng_for(1, 2, i))
        assert len(r["class_ids"]) == len(r["exemplar_ids"]) == 9
        assert len(r["context_labels"]) == 8
        assert len(set(zip(r["class_ids"], r["exemplar_ids"]))) == 9
        q = r["class_ids"][-1]
        if sampler == sample_bursty_episode:
            assert sorted(Counter(r["class_ids"][:8]).values()) == [1, 1, 3, 3]
            assert r["class_ids"][:8].count(q) == 3
        if sampler == sample_no_support_episode:
            assert q not in r["class_ids"][:8]
        if sampler == sample_icl_episode:
            assert sorted(Counter(r["class_ids"][:8]).values()) == [4, 4]
            assert set(r["class_ids"]) <= set(data.classes["val"])
            assert set(r["context_labels"]) == {0, 1}
        if sampler == sample_context_override_episode:
            assert r["target"] != data.labels[q]
            assert all(label != data.labels[cid] for cid, label in zip(r["class_ids"], r["context_labels"]))


def test_pairing_and_microbatches(data):
    a = training_records(data, 12, 30, 4, 0.5)
    assert a == training_records(data, 12, 30, 4, 0.5)
    assert a != training_records(data, 12, 31, 4, 0.5)
    assert a == training_records(data, 12, 30, 2, 0.5) + training_records(data, 12, 30, 2, 0.5, offset=2)
    batch = materialize(data, a)
    assert batch.images.shape == (4, 9, 1, 105, 105)
    assert batch.context_labels.shape == (4, 8)
    assert batch.images.dtype == torch.float32
    assert 0 <= batch.images.min() <= batch.images.max() <= 1


def test_immutable_banks(data):
    path = make_bank(data, "val", 31415, 16)
    bank, checksum = load_bank(path, data)
    assert checksum == load_bank(make_bank(data, "val", 31415, 16), data)[1]
    assert bank["banks"]["no_context"] == bank["banks"]["heldout_icl"]
    assert bank["banks"]["no_context_iwl"] == bank["banks"]["iwl"]
    assert checksum != load_bank(make_bank(data, "test", 92653, 16), data)[1]
    assert "images" not in json.dumps(bank)
