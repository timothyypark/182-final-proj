"""Tests for drawer-alpha split experiment setup."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from icl_dynamics.config import load_config, validate
from icl_dynamics.data.omniglot import Dataset, prepare
from icl_dynamics.data.singh_eval_banks import make_singh_bank, load_singh_bank
from icl_dynamics.data.episodes import rng_for


DRAWER_CONFIG = "configs/experiments/drawer_bursty50.yaml"


@pytest.fixture(scope="session")
def drawer_data():
    cfg = load_config(DRAWER_CONFIG)
    return prepare(cfg["dataset"])


@pytest.fixture
def drawer_config():
    cfg = load_config(DRAWER_CONFIG)
    cfg["training"]["device"] = "cpu"
    cfg["training"]["max_steps"] = 100
    cfg["training"]["log_every"] = 10
    cfg["training"]["eval_every_sequences"] = 3200
    cfg["training"]["threads"] = 1
    cfg["evaluation"]["episodes"] = 32
    cfg["evaluation"]["batch_size"] = 16
    return validate(cfg)


class TestDrawerSplit:
    def test_drawer_split_covers_14_6(self, drawer_data):
        for cid, splits in drawer_data.manifest["drawer_splits"].items():
            train_e = splits["train"]
            val_e = splits["val"]
            assert len(train_e) == 14, f"cid {cid}: got {len(train_e)} train exemplars"
            assert len(val_e) == 6, f"cid {cid}: got {len(val_e)} val exemplars"

    def test_drawer_split_disjoint(self, drawer_data):
        for cid, splits in drawer_data.manifest["drawer_splits"].items():
            train_e = set(splits["train"])
            val_e = set(splits["val"])
            assert train_e.isdisjoint(val_e), f"cid {cid}: train/val overlap"

    def test_drawer_split_covers_all_20(self, drawer_data):
        for cid, splits in drawer_data.manifest["drawer_splits"].items():
            all_e = set(splits["train"]) | set(splits["val"])
            assert all_e == set(range(20)), f"cid {cid}: missing exemplars"

    def test_augmentations_of_val_drawing_not_in_train(self, drawer_data):
        T = drawer_data.T
        for base_cid_str, splits in drawer_data.manifest["drawer_splits"].items():
            val_exemplars = set(splits["val"])
            train_exemplars = set(splits["train"])
            assert val_exemplars.isdisjoint(train_exemplars)

    def test_train_char_count(self, drawer_data):
        assert len(drawer_data.classes["train"]) == 964 * 8

    def test_heldout_alphabets_disjoint_from_train(self, drawer_data):
        m = drawer_data.manifest
        train_alphas = set()
        for rec in m["records"][::20]:
            if rec["split"] == "train":
                train_alphas.add(rec.get("alphabet", ""))
        for rec in m["records"][::20]:
            if rec["split"] == "icl_heldout":
                assert rec["alphabet"] not in train_alphas

    def test_classes_pairwise_disjoint(self, drawer_data):
        train = set(drawer_data.classes["train"])
        icl_heldout = set(drawer_data.classes["icl_heldout"])
        assert train.isdisjoint(icl_heldout)

    def test_all_1623_base_chars_covered(self, drawer_data):
        T = drawer_data.T
        all_bases = set()
        for vcids in drawer_data.classes.values():
            for v in vcids:
                all_bases.add(v // T)
        assert all_bases == set(range(1623))

    def test_20_heldout_alphabets(self, drawer_data):
        m = drawer_data.manifest
        assert len(m["heldout_alphabets"]) == 20

    def test_heldout_has_659_base_chars(self, drawer_data):
        assert len(drawer_data.classes["icl_heldout"]) == 659 * 8


class TestDrawerSampler:
    def test_sampler_only_emits_train_drawers(self, drawer_data):
        from icl_dynamics.data.singh_sampler import SinghSampler

        T = drawer_data.T
        n_base = 1623
        fake_features = torch.randn(n_base, T, 20, 512)
        train_exemplar_ids = drawer_data.drawer_exemplars["train"]
        sampler = SinghSampler(
            fake_features,
            drawer_data.classes["train"],
            drawer_data.labels,
            T,
            "cpu",
            train_exemplar_ids=train_exemplar_ids,
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(42)
        for _ in range(50):
            features, ctx_labels, targets = sampler.sample_batch(64, 0.5, gen)

    def test_sampler_exemplars_in_train_drawer(self, drawer_data):
        from icl_dynamics.data.singh_sampler import SinghSampler

        T = drawer_data.T
        n_base = 1623
        sentinel = torch.full((n_base, T, 20, 512), -999.0)
        train_exemplar_ids = drawer_data.drawer_exemplars["train"]
        for base_cid, eids in train_exemplar_ids.items():
            for eid in eids:
                for t in range(T):
                    sentinel[base_cid, t, eid] = torch.randn(512)

        sampler = SinghSampler(
            sentinel,
            drawer_data.classes["train"],
            drawer_data.labels,
            T,
            "cpu",
            train_exemplar_ids=train_exemplar_ids,
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0)
        for _ in range(100):
            features, ctx_labels, targets = sampler.sample_batch(32, 0.5, gen)
            assert (features != -999.0).any(dim=-1).all(), "sampler accessed non-train drawer exemplar"


class TestDrawerEvalBanks:
    def test_icl_heldout_uses_heldout_classes(self, drawer_data):
        path = make_singh_bank(drawer_data, "drawer", 31415, 100)
        bank, _ = load_singh_bank(path, drawer_data)
        heldout_set = set(drawer_data.classes["icl_heldout"])
        for rec in bank["banks"]["icl_heldout"]:
            assert all(c in heldout_set for c in rec["class_ids"])

    def test_icl_evals_different_exemplar_for_query_match(self, drawer_data):
        path = make_singh_bank(drawer_data, "drawer", 31415, 500)
        bank, _ = load_singh_bank(path, drawer_data)
        for mode in ["icl_heldout", "icl_known"]:
            for i, rec in enumerate(bank["banks"][mode]):
                q_cid = rec["class_ids"][2]
                q_eid = rec["exemplar_ids"][2]
                for j in range(2):
                    if rec["class_ids"][j] == q_cid:
                        assert rec["exemplar_ids"][j] != q_eid, (
                            f"{mode} ep {i}: same exemplar as query"
                        )

    def test_icl_known_uses_val_drawers(self, drawer_data):
        T = drawer_data.T
        path = make_singh_bank(drawer_data, "drawer", 31415, 100)
        bank, _ = load_singh_bank(path, drawer_data)
        for rec in bank["banks"]["icl_known"]:
            for j, cid in enumerate(rec["class_ids"]):
                base = cid // T
                eid = rec["exemplar_ids"][j]
                assert eid in drawer_data.drawer_exemplars["val"][base]

    def test_iwl_train_uses_train_drawers(self, drawer_data):
        T = drawer_data.T
        path = make_singh_bank(drawer_data, "drawer", 31415, 100)
        bank, _ = load_singh_bank(path, drawer_data)
        for rec in bank["banks"]["iwl_train"]:
            for j, cid in enumerate(rec["class_ids"]):
                base = cid // T
                eid = rec["exemplar_ids"][j]
                assert eid in drawer_data.drawer_exemplars["train"][base]

    def test_iwl_val_uses_val_drawers(self, drawer_data):
        T = drawer_data.T
        path = make_singh_bank(drawer_data, "drawer", 31415, 100)
        bank, _ = load_singh_bank(path, drawer_data)
        for rec in bank["banks"]["iwl_val"]:
            for j, cid in enumerate(rec["class_ids"]):
                base = cid // T
                eid = rec["exemplar_ids"][j]
                assert eid in drawer_data.drawer_exemplars["val"][base]

    def test_iwl_modes_scored_full_vocab(self, drawer_data):
        path = make_singh_bank(drawer_data, "drawer", 31415, 32)
        bank, _ = load_singh_bank(path, drawer_data)
        for mode in ["iwl_train", "iwl_val"]:
            for rec in bank["banks"][mode]:
                assert rec["candidate_labels"] is None

    def test_icl_ciwl_flip_modes_have_candidate_labels(self, drawer_data):
        path = make_singh_bank(drawer_data, "drawer", 31415, 32)
        bank, _ = load_singh_bank(path, drawer_data)
        for mode in ["icl_heldout", "icl_known", "ciwl_val", "flip_val"]:
            for rec in bank["banks"][mode]:
                assert rec["candidate_labels"] is not None
                assert len(rec["candidate_labels"]) == 2

    def test_bank_idempotent(self, drawer_data):
        p1 = make_singh_bank(drawer_data, "drawer", 999, 16)
        p2 = make_singh_bank(drawer_data, "drawer", 999, 16)
        assert json.loads(Path(p1).read_text()) == json.loads(Path(p2).read_text())

    def test_all_6_modes_present(self, drawer_data):
        path = make_singh_bank(drawer_data, "drawer", 31415, 16)
        bank, _ = load_singh_bank(path, drawer_data)
        expected = {
            "icl_heldout", "icl_known",
            "iwl_train", "iwl_val",
            "ciwl_val", "flip_val",
        }
        assert set(bank["banks"].keys()) == expected


class TestOldSplitUnchanged:
    def test_old_aug8_split_hash_unchanged(self):
        cfg = load_config("configs/experiments/bursty50_aug8.yaml")
        data = Dataset(cfg["dataset"])
        old_manifest = data.manifest
        assert old_manifest.get("split_mode") is None
        assert old_manifest["schema"] == 1

    def test_old_singh_config_still_loads(self):
        cfg = load_config("configs/experiments/singh_bursty100.yaml")
        cfg = validate(cfg)
        data = Dataset(cfg["dataset"])
        assert not data.has_drawer_split
        assert len(data.classes["train"]) == 1055 * 8

    def test_old_singh_bank_still_builds(self):
        cfg = load_config("configs/experiments/singh_bursty100.yaml")
        cfg = validate(cfg)
        data = Dataset(cfg["dataset"])
        path = make_singh_bank(data, "val", 31415, 16)
        bank, _ = load_singh_bank(path, data)
        assert "icl_singh" in bank["banks"]
        assert "iwl" in bank["banks"]


class TestDrawerJobList:
    def test_job_list_has_18_jobs(self):
        jobs = json.loads(Path("configs/drawer50_adamw_jobs.json").read_text())
        assert len(jobs) == 18

    def test_job_list_covers_lrs_and_seeds(self):
        jobs = json.loads(Path("configs/drawer50_adamw_jobs.json").read_text())
        lrs = sorted(set(j["lr"] for j in jobs))
        seeds = sorted(set(j["seed"] for j in jobs))
        assert len(lrs) == 6
        assert seeds == [0, 1, 2]
        for j in jobs:
            assert j["experiment"] == "drawer_bursty50"
            assert j["optimizer"] == "adamw"

    def test_launcher_accepts_drawer_experiment(self):
        from icl_dynamics.singh_launcher import EXPERIMENTS, EXTRA_EXPERIMENTS
        assert "drawer_bursty50" in EXTRA_EXPERIMENTS


@pytest.mark.integration
class TestDrawerSmokeRun:
    def _make_tiny_features(self, data_root, n_classes=1623, T=8):
        feat_path = Path(data_root) / "features.npy"
        meta_path = Path(data_root) / "features_meta.json"
        if feat_path.exists():
            return feat_path
        rng = np.random.default_rng(42)
        feats = rng.standard_normal((n_classes, T, 20, 512)).astype(np.float32)
        np.save(feat_path, feats)
        from icl_dynamics.data.omniglot import file_hash, atomic_json
        h = file_hash(feat_path)
        atomic_json(meta_path, {"features_sha256": h, "weights": None, "shape": list(feats.shape)})
        return feat_path

    def test_smoke_training_run(self, drawer_data, drawer_config, tmp_path):
        import copy
        from icl_dynamics.training.singh_runner import singh_train

        self._make_tiny_features(drawer_config["dataset"]["root"])
        make_singh_bank(
            drawer_data, "drawer",
            drawer_config["seeds"]["evaluation"],
            drawer_config["evaluation"]["episodes"],
        )

        cfg = copy.deepcopy(drawer_config)
        cfg["training"]["max_steps"] = 50
        cfg["training"]["log_every"] = 10
        cfg["training"]["eval_every_sequences"] = 1600

        directory = singh_train(cfg, run_dir=tmp_path / "drawer_smoke")

        val_log = directory / "validation.jsonl"
        assert val_log.exists()
        lines = val_log.read_text().strip().splitlines()
        assert len(lines) > 0
        last = json.loads(lines[-1])
        metrics = last["metrics"]
        expected_modes = {
            "icl_heldout", "icl_known",
            "iwl_train", "iwl_val",
            "ciwl_val", "flip_val",
        }
        assert set(metrics.keys()) == expected_modes, f"got {set(metrics.keys())}"
