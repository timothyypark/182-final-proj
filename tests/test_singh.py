"""Tests for Singh-style experiment mode."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from icl_dynamics.config import load_config, validate
from icl_dynamics.data.omniglot import Dataset
from icl_dynamics.data.singh_eval_banks import (
    make_singh_bank,
    load_singh_bank,
    _sample_icl,
    _sample_iwl,
    _sample_ciwl,
    _sample_flip,
)
from icl_dynamics.data.episodes import rng_for
from icl_dynamics.models.singh_transformer import SinghClassifier, SinghTransformer
from icl_dynamics.optim.factory import build_singh_optimizers
from icl_dynamics.optim.singh_groups import singh_parameter_groups
from icl_dynamics.training.singh_runner import LOG_CHECKPOINT_STEPS


SINGH_CONFIG = "configs/experiments/singh_bursty100.yaml"


@pytest.fixture(scope="session")
def aug_data():
    cfg = load_config("configs/experiments/bursty50_aug8.yaml")
    return Dataset(cfg["dataset"])


@pytest.fixture
def singh_config():
    cfg = load_config(SINGH_CONFIG)
    cfg["training"]["device"] = "cpu"
    cfg["training"]["max_steps"] = 100
    cfg["training"]["log_every"] = 10
    cfg["training"]["eval_every_sequences"] = 3200
    cfg["training"]["threads"] = 1
    cfg["evaluation"]["episodes"] = 32
    cfg["evaluation"]["batch_size"] = 16
    return validate(cfg)


# =========================================================================
# 1. Sampler properties
# =========================================================================


class TestSinghSamplerBursty:
    def test_bursty_structure(self, aug_data):
        for i in range(100):
            rng = rng_for(0, 0, i)
            rec = _sample_icl(aug_data, rng, "train")
            assert len(rec["class_ids"]) == 3
            assert len(rec["context_labels"]) == 2
            assert len(rec["exemplar_ids"]) == 3
            cids = rec["class_ids"]
            assert len(set(cids[:2])) <= 2
            assert cids[2] in cids[:2]

    def test_bursty_distinct_bases(self, aug_data):
        T = aug_data.T
        for i in range(200):
            rng = rng_for(0, 0, i)
            rec = _sample_icl(aug_data, rng, "train")
            bases = [c // T for c in rec["class_ids"]]
            unique_cids = set(rec["class_ids"])
            unique_bases = set(bases)
            assert len(unique_bases) == len(unique_cids)

    def test_bursty_relabeled(self, aug_data):
        for i in range(50):
            rng = rng_for(0, 0, i)
            rec = _sample_icl(aug_data, rng, "train")
            assert set(rec["context_labels"]) == {0, 1}
            assert rec["target"] in (0, 1)
            assert sorted(rec["candidate_labels"]) == [0, 1]

    def test_with_replacement_exemplars(self, aug_data):
        seen_equal = False
        for i in range(500):
            rng = rng_for(1, 1, i)
            rec = _sample_icl(aug_data, rng, "train")
            query_cid = rec["class_ids"][2]
            for j in range(2):
                if rec["class_ids"][j] == query_cid and rec["exemplar_ids"][j] == rec["exemplar_ids"][2]:
                    seen_equal = True
                    break
        assert seen_equal, "Expected context exemplar == query image with p=1/20 over 500 trials"


class TestSinghSamplerNonBursty:
    def test_nonbursty_iwl_structure(self, aug_data):
        for i in range(100):
            rng = rng_for(0, 0, i)
            rec = _sample_iwl(aug_data, rng)
            assert len(rec["class_ids"]) == 3
            query = rec["class_ids"][2]
            assert query not in rec["class_ids"][:2]
            bases = [c // aug_data.T for c in rec["class_ids"]]
            assert len(set(bases)) == 3

    def test_nonbursty_true_labels(self, aug_data):
        for i in range(50):
            rng = rng_for(0, 0, i)
            rec = _sample_iwl(aug_data, rng)
            for j in range(2):
                assert rec["context_labels"][j] == aug_data.labels[rec["class_ids"][j]]
            assert rec["target"] == aug_data.labels[rec["class_ids"][2]]


class TestSinghSamplerCIWL:
    def test_ciwl_structure(self, aug_data):
        for i in range(100):
            rng = rng_for(0, 0, i)
            rec = _sample_ciwl(aug_data, rng)
            assert len(rec["class_ids"]) == 3
            query = rec["class_ids"][2]
            assert query not in rec["class_ids"][:2]
            assert rec["target"] == aug_data.labels[query]
            query_label = aug_data.labels[query]
            assert query_label in rec["context_labels"]

    def test_ciwl_distinct_bases(self, aug_data):
        T = aug_data.T
        for i in range(100):
            rng = rng_for(0, 0, i)
            rec = _sample_ciwl(aug_data, rng)
            bases = [c // T for c in rec["class_ids"]]
            assert len(set(bases)) == 3


class TestSinghSamplerFlip:
    def test_flip_structure(self, aug_data):
        for i in range(100):
            rng = rng_for(0, 0, i)
            rec = _sample_flip(aug_data, rng)
            assert len(rec["class_ids"]) == 3
            query = rec["class_ids"][2]
            assert query in rec["class_ids"][:2]
            a, b = set(rec["class_ids"][:2])
            assert rec["memorized_target"] == aug_data.labels[query]
            flipped = {a: aug_data.labels[b], b: aug_data.labels[a]}
            for j in range(2):
                assert rec["context_labels"][j] == flipped[rec["class_ids"][j]]
            assert rec["target"] == flipped[query]


class TestSinghSamplerDeterminism:
    def test_deterministic(self, aug_data):
        recs1 = [_sample_icl(aug_data, rng_for(0, s, 0), "train") for s in range(10)]
        recs2 = [_sample_icl(aug_data, rng_for(0, s, 0), "train") for s in range(10)]
        assert recs1 == recs2

    def test_different_seeds(self, aug_data):
        r1 = _sample_icl(aug_data, rng_for(0, 0, 0), "train")
        r2 = _sample_icl(aug_data, rng_for(1, 0, 0), "train")
        assert r1 != r2


# =========================================================================
# 2. Evaluator construction
# =========================================================================


@pytest.mark.integration
class TestSinghEvalBanks:
    def test_make_and_load(self, aug_data):
        path = make_singh_bank(aug_data, "val", 31415, 32)
        bank, h = load_singh_bank(path, aug_data)
        assert bank["evaluator_style"] == "singh"
        assert "icl_singh" in bank["banks"]
        assert "iwl" in bank["banks"]
        assert "ciwl" in bank["banks"]
        assert "flip" in bank["banks"]
        assert "icl_heldout" in bank["banks"]
        for mode, records in bank["banks"].items():
            assert len(records) == 32

    def test_icl_heldout_uses_val_classes(self, aug_data):
        path = make_singh_bank(aug_data, "val", 31415, 16)
        bank, _ = load_singh_bank(path, aug_data)
        val_set = set(aug_data.classes["val"])
        for rec in bank["banks"]["icl_heldout"]:
            assert all(c in val_set for c in rec["class_ids"])

    def test_icl_singh_uses_train_classes(self, aug_data):
        path = make_singh_bank(aug_data, "val", 31415, 16)
        bank, _ = load_singh_bank(path, aug_data)
        train_set = set(aug_data.classes["train"])
        for rec in bank["banks"]["icl_singh"]:
            assert all(c in train_set for c in rec["class_ids"])

    def test_idempotent(self, aug_data):
        p1 = make_singh_bank(aug_data, "val", 99, 8)
        p2 = make_singh_bank(aug_data, "val", 99, 8)
        assert json.loads(Path(p1).read_text()) == json.loads(Path(p2).read_text())


# =========================================================================
# 3. Oracle checks
# =========================================================================


class TestOracleChecks:
    """Oracle checks verify evaluator construction:
    - A model that copies the label of the matching context exemplar scores ~1 on ICL/flip.
    - A model that memorizes class->label scores ~1 on IWL/CIWL and ~0 on flip.
    We use structured fake features where each (base, transform) class has a unique mean
    so cosine similarity correctly identifies the matching context class.
    """

    @staticmethod
    def _make_structured_features(n_base=1623, T=8, n_exemplars=20, dim=512):
        """Each class gets a unique unit-norm centroid; exemplars add small noise."""
        rng = np.random.default_rng(42)
        centroids = rng.standard_normal((n_base, T, dim)).astype(np.float32)
        norms = np.linalg.norm(centroids, axis=-1, keepdims=True)
        centroids = centroids / norms
        features = np.zeros((n_base, T, n_exemplars, dim), dtype=np.float32)
        for c in range(n_base):
            for t in range(T):
                noise = rng.standard_normal((n_exemplars, dim)).astype(np.float32) * 0.01
                features[c, t] = centroids[c, t] + noise
        return torch.from_numpy(features)

    def _oracle_copy_logits(self, features, context_labels, n_labels):
        """Oracle: for each query, output the label of the best-matching context class."""
        b = features.shape[0]
        logits = torch.full((b, n_labels), -100.0)
        for i in range(b):
            q_feat = features[i, 2]
            best_j = None
            best_sim = -float("inf")
            for j in range(2):
                sim = F.cosine_similarity(q_feat.unsqueeze(0), features[i, j].unsqueeze(0)).item()
                if sim > best_sim:
                    best_sim = sim
                    best_j = j
            logits[i, context_labels[i, best_j]] = 100.0
        return logits

    def _oracle_memorize_logits(self, records, labels, n_labels):
        """Oracle: output the memorized (true training) label of the query class."""
        b = len(records)
        logits = torch.full((b, n_labels), -100.0)
        for i, rec in enumerate(records):
            query_cid = rec["class_ids"][2]
            if query_cid in labels:
                logits[i, labels[query_cid]] = 100.0
        return logits

    def test_copy_oracle_on_icl(self, aug_data):
        path = make_singh_bank(aug_data, "val", 777, 100)
        bank, _ = load_singh_bank(path, aug_data)
        from icl_dynamics.data.singh_sampler import SinghEvalBank

        fake_features = self._make_structured_features()

        for mode in ("icl_singh", "icl_heldout"):
            if mode not in bank["banks"]:
                continue
            eval_bank = SinghEvalBank(bank["banks"][mode], fake_features, aug_data.T, "cpu")
            correct = 0
            for i in range(len(eval_bank)):
                feats = eval_bank.features[i:i+1]
                ctx = eval_bank.context_labels[i:i+1]
                target = eval_bank.targets[i].item()
                logits = self._oracle_copy_logits(feats, ctx, aug_data.n_labels)
                cands = eval_bank.candidate_labels[i]
                restricted = cands[logits[0, cands].argmax()].item()
                if restricted == target:
                    correct += 1
            assert correct / len(eval_bank) > 0.95, f"{mode}: {correct}/100"

    def test_copy_oracle_on_flip(self, aug_data):
        """Copy oracle scores ~1 on flip (pure ICL behavior)."""
        path = make_singh_bank(aug_data, "val", 777, 100)
        bank, _ = load_singh_bank(path, aug_data)
        from icl_dynamics.data.singh_sampler import SinghEvalBank

        fake_features = self._make_structured_features()
        eval_bank = SinghEvalBank(bank["banks"]["flip"], fake_features, aug_data.T, "cpu")
        correct = 0
        for i in range(len(eval_bank)):
            feats = eval_bank.features[i:i+1]
            ctx = eval_bank.context_labels[i:i+1]
            target = eval_bank.targets[i].item()
            logits = self._oracle_copy_logits(feats, ctx, aug_data.n_labels)
            cands = eval_bank.candidate_labels[i]
            restricted = cands[logits[0, cands].argmax()].item()
            if restricted == target:
                correct += 1
        assert correct / len(eval_bank) > 0.95, f"flip: {correct}/100"

    def test_memorize_oracle_on_iwl(self, aug_data):
        """Memorize oracle scores ~1 on IWL (full vocab)."""
        path = make_singh_bank(aug_data, "val", 777, 100)
        bank, _ = load_singh_bank(path, aug_data)
        records = bank["banks"]["iwl"]
        logits = self._oracle_memorize_logits(records, aug_data.labels, aug_data.n_labels)
        targets = torch.tensor([r["target"] for r in records])
        acc = (logits.argmax(-1) == targets).float().mean().item()
        assert acc > 0.95, f"iwl memorize: {acc}"

    def test_memorize_oracle_on_ciwl(self, aug_data):
        """Memorize oracle scores ~1 on CIWL (restricted to context labels)."""
        path = make_singh_bank(aug_data, "val", 777, 100)
        bank, _ = load_singh_bank(path, aug_data)
        records = bank["banks"]["ciwl"]
        logits = self._oracle_memorize_logits(records, aug_data.labels, aug_data.n_labels)
        targets = torch.tensor([r["target"] for r in records])
        correct = 0
        for i, rec in enumerate(records):
            cands = torch.tensor(rec["candidate_labels"])
            restricted = cands[logits[i, cands].argmax()].item()
            if restricted == targets[i].item():
                correct += 1
        assert correct / len(records) > 0.95, f"ciwl memorize restricted: {correct}/{len(records)}"

    def test_memorize_oracle_scores_low_on_flip(self, aug_data):
        """Memorize oracle scores ~0 on flip (the memorized label is the wrong answer)."""
        path = make_singh_bank(aug_data, "val", 777, 100)
        bank, _ = load_singh_bank(path, aug_data)
        records = bank["banks"]["flip"]
        logits = self._oracle_memorize_logits(records, aug_data.labels, aug_data.n_labels)
        targets = torch.tensor([r["target"] for r in records])
        correct = 0
        for i, rec in enumerate(records):
            cands = torch.tensor(rec["candidate_labels"])
            restricted = cands[logits[i, cands].argmax()].item()
            if restricted == targets[i].item():
                correct += 1
        assert correct / len(records) < 0.1, f"flip memorize should be low: {correct}/{len(records)}"


# =========================================================================
# 4. Causal masking
# =========================================================================


class TestSinghCausalMask:
    def test_causal_attention(self):
        model = SinghTransformer(width=64, heads=8, layers=2).eval()
        tokens = torch.randn(2, 5, 64)
        changed = tokens.clone()
        changed[:, 3:] = torch.randn_like(changed[:, 3:]) * 10
        with torch.no_grad():
            before = model(tokens)
            after = model(changed)
        torch.testing.assert_close(before[:, :3], after[:, :3], rtol=0, atol=0)
        assert not torch.equal(before[:, 3:], after[:, 3:])


# =========================================================================
# 5. Optimizer groups
# =========================================================================


class TestSinghOptimizerGroups:
    def test_treatment_is_exactly_qkvo(self):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=100)
        treatment, control, manifest = singh_parameter_groups(model)
        treatment_names = {r["name"] for r in manifest if r["group"] == "treatment"}
        expected = set()
        for i in range(2):
            for suffix in ("attention.q.weight", "attention.k.weight", "attention.v.weight", "attention.o.weight"):
                expected.add(f"transformer.blocks.{i}.{suffix}")
        assert treatment_names == expected
        assert len(treatment) == 8  # 2 layers x 4 matrices

    def test_all_params_assigned(self):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=100)
        treatment, control, manifest = singh_parameter_groups(model)
        all_assigned = set(id(p) for p in treatment + control)
        all_params = set(id(p) for p in model.parameters())
        assert all_assigned == all_params

    @pytest.mark.parametrize("optimizer", ["adamw", "sgd_momentum", "muon"])
    def test_build_singh_optimizers(self, optimizer):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=100)
        cfg = load_config(f"configs/optimizers/{optimizer}.yaml")["optimizer"]
        bundle = build_singh_optimizers(model, cfg)
        assert len(bundle.optimizers) == 2
        assert len(bundle.manifest) == len(list(model.parameters()))


# =========================================================================
# 6. Resume equivalence
# =========================================================================


@pytest.mark.integration
class TestSinghResume:
    def _make_tiny_features(self, data_root, n_classes=1623, T=8):
        feat_path = Path(data_root) / "features.npy"
        meta_path = Path(data_root) / "features_meta.json"
        rng = np.random.default_rng(42)
        feats = rng.standard_normal((n_classes, T, 20, 512)).astype(np.float32)
        np.save(feat_path, feats)
        from icl_dynamics.data.omniglot import file_hash, atomic_json
        h = file_hash(feat_path)
        atomic_json(meta_path, {"features_sha256": h, "weights": None, "shape": list(feats.shape)})
        return feat_path

    def test_resume_exact(self, aug_data, singh_config, tmp_path):
        from icl_dynamics.training.singh_runner import singh_train
        from icl_dynamics.training.checkpoints import load_checkpoint

        self._make_tiny_features(singh_config["dataset"]["root"])
        make_singh_bank(aug_data, "val", singh_config["seeds"]["evaluation"], singh_config["evaluation"]["episodes"])

        cfg = copy.deepcopy(singh_config)
        cfg["training"]["max_steps"] = 20
        cfg["training"]["log_every"] = 5
        cfg["training"]["eval_every_sequences"] = 0

        continuous = singh_train(cfg, run_dir=tmp_path / "continuous")

        partial_cfg = copy.deepcopy(cfg)
        partial_cfg["training"]["max_steps"] = 10
        interrupted = singh_train(partial_cfg, run_dir=tmp_path / "interrupted")

        ckpt_path = interrupted / "checkpoints" / "step_000010.pt"
        if not ckpt_path.exists():
            ckpts = sorted((interrupted / "checkpoints").glob("step_*.pt"))
            ckpt_path = ckpts[-1]

        resume_cfg = copy.deepcopy(cfg)
        resume_cfg["training"]["max_steps"] = 20
        resumed = singh_train(resume_cfg, resume=ckpt_path, run_dir=interrupted)

        s_cont = load_checkpoint(continuous / "checkpoints" / "step_000020.pt")
        ckpts = sorted((resumed / "checkpoints").glob("step_*.pt"))
        s_res = load_checkpoint(ckpts[-1])

        for key in s_cont["model_state"]:
            torch.testing.assert_close(
                s_cont["model_state"][key],
                s_res["model_state"][key],
                rtol=0, atol=0,
                msg=f"Mismatch in {key}",
            )

    def test_resume_exact_subgroup_freeze(self, aug_data, singh_config, tmp_path):
        from icl_dynamics.training.singh_runner import singh_train
        from icl_dynamics.training.checkpoints import load_checkpoint

        self._make_tiny_features(singh_config["dataset"]["root"])
        make_singh_bank(aug_data, "val", singh_config["seeds"]["evaluation"], singh_config["evaluation"]["episodes"])

        cfg = copy.deepcopy(singh_config)
        cfg["training"]["max_steps"] = 20
        cfg["training"]["log_every"] = 5
        cfg["training"]["eval_every_sequences"] = 0
        cfg["training"]["freeze"] = {"group": "ctl_tables", "at_step": 5}

        continuous = singh_train(cfg, run_dir=tmp_path / "continuous")
        partial_cfg = copy.deepcopy(cfg)
        partial_cfg["training"]["max_steps"] = 10
        interrupted = singh_train(partial_cfg, run_dir=tmp_path / "interrupted")
        ckpt_path = sorted((interrupted / "checkpoints").glob("step_*.pt"))[-1]
        resumed = singh_train(copy.deepcopy(cfg), resume=ckpt_path, run_dir=interrupted)

        s_cont = load_checkpoint(continuous / "checkpoints" / "step_000020.pt")
        s_res = load_checkpoint(sorted((resumed / "checkpoints").glob("step_*.pt"))[-1])
        for key in s_cont["model_state"]:
            torch.testing.assert_close(s_cont["model_state"][key], s_res["model_state"][key],
                                       rtol=0, atol=0, msg=f"Mismatch in {key}")
        s_ckpt = load_checkpoint(ckpt_path)
        for key in ("label_embedding.weight", "head.weight", "head.bias"):
            torch.testing.assert_close(s_ckpt["model_state"][key], s_res["model_state"][key], rtol=0, atol=0)

    def test_max_steps_extension(self, aug_data, singh_config, tmp_path):
        from icl_dynamics.training.singh_runner import singh_train
        from icl_dynamics.training.checkpoints import load_checkpoint

        self._make_tiny_features(singh_config["dataset"]["root"])
        make_singh_bank(aug_data, "val", singh_config["seeds"]["evaluation"], singh_config["evaluation"]["episodes"])

        cfg = copy.deepcopy(singh_config)
        cfg["training"]["max_steps"] = 10
        cfg["training"]["log_every"] = 5
        cfg["training"]["eval_every_sequences"] = 0
        d = singh_train(cfg, run_dir=tmp_path / "run")

        ckpts = sorted((d / "checkpoints").glob("step_*.pt"))
        ckpt_path = ckpts[-1]

        ext_cfg = copy.deepcopy(cfg)
        ext_cfg["training"]["max_steps"] = 20
        d2 = singh_train(ext_cfg, resume=ckpt_path, run_dir=d)

        ckpts2 = sorted((d2 / "checkpoints").glob("step_*.pt"))
        final = load_checkpoint(ckpts2[-1])
        assert final["global_step"] == 20


# =========================================================================
# 7. Log checkpoint schedule
# =========================================================================


class TestLogCheckpointSchedule:
    def test_step_0_included(self):
        assert 0 in LOG_CHECKPOINT_STEPS

    def test_all_positive_after_zero(self):
        for s in LOG_CHECKPOINT_STEPS:
            assert s >= 0

    def test_sorted_and_deduplicated(self):
        assert LOG_CHECKPOINT_STEPS == sorted(set(LOG_CHECKPOINT_STEPS))

    def test_approximately_10_per_decade(self):
        steps = [s for s in LOG_CHECKPOINT_STEPS if 100 <= s <= 1000]
        assert len(steps) >= 8
        steps = [s for s in LOG_CHECKPOINT_STEPS if 1000 <= s <= 10000]
        assert len(steps) >= 8

    def test_covers_range_up_to_2M(self):
        assert max(LOG_CHECKPOINT_STEPS) >= 1_900_000


# =========================================================================
# 8. Feature extraction (tiny/offline)
# =========================================================================


@pytest.mark.integration
class TestFeatureExtraction:
    def test_extract_tiny_no_weights(self, tmp_path):
        from icl_dynamics.data.features import extract_features
        images_path = Path("data/omniglot/images.npy")
        if not images_path.exists():
            pytest.skip("images.npy not found")
        feat_path, meta = extract_features(
            images_path,
            tmp_path / "features",
            n_transforms=8,
            device="cpu",
            batch_size=16,
            limit=2,
            weights_name=None,
        )
        assert feat_path.exists()
        feats = np.load(feat_path)
        assert feats.shape == (2, 8, 20, 512)
        assert feats.dtype == np.float32
        meta_path = tmp_path / "features" / "features_meta.json"
        assert meta_path.exists()
        meta_data = json.loads(meta_path.read_text())
        assert meta_data["weights"] is None


# =========================================================================
# 9. Model shape and forward pass
# =========================================================================


class TestSinghModel:
    def test_forward_shape(self):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=8440)
        features = torch.randn(4, 3, 512)
        ctx_labels = torch.randint(0, 8440, (4, 2))
        logits = model(features, ctx_labels)
        assert logits.shape == (4, 8440)

    def test_sequence_length_is_5(self):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=100)
        features = torch.randn(2, 3, 512)
        ctx_labels = torch.randint(0, 100, (2, 2))
        with torch.no_grad():
            ctx_feat = model.feature_proj(features[:, :2])
            ctx_lab = model.label_embedding(ctx_labels)
            query_feat = model.feature_proj(features[:, 2:3])
            tokens = torch.cat([
                ctx_feat[:, 0:1], ctx_lab[:, 0:1],
                ctx_feat[:, 1:2], ctx_lab[:, 1:2],
                query_feat,
            ], dim=1)
            assert tokens.shape == (2, 5, 64)

    def test_lecun_normal_init(self):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=100)
        w = model.feature_proj.weight
        fan_in = w.shape[1]
        expected_std = math.sqrt(1.0 / fan_in)
        assert abs(w.std().item() - expected_std) < 0.1

    def test_label_embedding_init(self):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=1000)
        w = model.label_embedding.weight
        assert abs(w.std().item() - 0.02) < 0.01


# =========================================================================
# 10. GPU sampler: all 3 bases distinct for non-bursty
# =========================================================================


class TestSinghSamplerDistinctBases:
    """The vectorized GPU sampler must produce 3 distinct bases in every non-bursty sequence."""

    def test_base_selection_arithmetic_always_3_distinct(self):
        """Directly test the base-index arithmetic used by the sampler for non-bursty."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(42)
        n_bases = 1055
        for _ in range(200):
            batch_size = 64
            query_base_idx = torch.randint(0, n_bases, (batch_size,), generator=gen)
            d1_raw = torch.randint(0, n_bases - 1, (batch_size,), generator=gen)
            dist1_base_idx = d1_raw + (d1_raw >= query_base_idx).long()
            d2_raw = torch.randint(0, n_bases - 2, (batch_size,), generator=gen)
            lo = torch.min(query_base_idx, dist1_base_idx)
            hi = torch.max(query_base_idx, dist1_base_idx)
            dist2_base_idx = d2_raw + (d2_raw >= lo).long()
            dist2_base_idx = dist2_base_idx + (dist2_base_idx >= hi).long()
            stacked = torch.stack([query_base_idx, dist1_base_idx, dist2_base_idx], dim=1)
            for i in range(batch_size):
                vals = stacked[i].tolist()
                assert len(set(vals)) == 3, f"Non-distinct bases: {vals}"

    @pytest.mark.parametrize("p_bursty", [0.0, 0.5])
    def test_sampler_nonbursty_all_bases_distinct(self, aug_data, p_bursty):
        """With p_bursty < 1, the non-bursty sequences must have all 3 distinct bases."""
        for i in range(200):
            rng = rng_for(0, i, 0)
            rec = _sample_iwl(aug_data, rng)
            bases = [c // aug_data.T for c in rec["class_ids"]]
            assert len(set(bases)) == 3, f"Non-distinct bases in IWL: {bases}"


# =========================================================================
# 11. Eval bank base distinctness
# =========================================================================


@pytest.mark.integration
class TestSinghEvalBankDistinctBases:
    """All Singh eval bank modes must have distinct base characters."""

    def test_all_modes_distinct_bases(self, aug_data):
        T = aug_data.T
        path = make_singh_bank(aug_data, "val", 31415, 100)
        bank, _ = load_singh_bank(path, aug_data)
        for mode, records in bank["banks"].items():
            for i, rec in enumerate(records):
                bases = [c // T for c in rec["class_ids"]]
                unique_cids = set(rec["class_ids"])
                unique_bases = set(bases)
                assert len(unique_bases) == len(unique_cids), (
                    f"{mode} ep {i}: base collision among class_ids={rec['class_ids']}"
                )


# =========================================================================
# 12. singh-select on fake run logs
# =========================================================================


class TestSinghSelect:
    def _make_fake_runs(self, tmp_path, experiments, optimizers, lrs, seed=100):
        """Create fake run directories with train.jsonl and config.json."""
        for exp in experiments:
            pb = 1.0 if "bursty100" in exp else 0.5
            for opt in optimizers:
                for lr in lrs[opt]:
                    from icl_dynamics.config import digest
                    cfg = {
                        "model": {"style": "singh", "layers": 2, "width": 64, "heads": 8},
                        "optimizer": {"name": opt, "lr": lr},
                        "training": {"max_steps": 100, "p_bursty": pb, "batch_size": 32},
                        "seeds": {"initialization": seed},
                    }
                    config_hash = digest(cfg)[:16]
                    run_dir = tmp_path / exp / "gpt_2l_64d" / opt / f"seed_{seed}" / config_hash
                    run_dir.mkdir(parents=True, exist_ok=True)
                    (run_dir / "config.json").write_text(json.dumps(cfg))
                    # Write fake training log
                    rows = []
                    for step in range(10, 101, 10):
                        loss = lr * 1000 + (100 - step) * 0.01  # lower LR -> lower loss
                        rows.append(json.dumps({"step": step, "loss": loss}))
                    (run_dir / "train.jsonl").write_text("\n".join(rows) + "\n")

    def test_select_picks_lowest_loss(self, tmp_path):
        from icl_dynamics.cli import _singh_select
        experiments = ["singh_bursty100", "singh_bursty50"]
        optimizers = ["adamw", "sgd_momentum", "muon"]
        lrs = {
            "adamw": [1e-5, 1e-4, 1e-3],
            "sgd_momentum": [1e-3, 1e-2, 1e-1],
            "muon": [1e-4, 1e-3, 1e-2],
        }
        self._make_fake_runs(tmp_path, experiments, optimizers, lrs)
        output = tmp_path / "selection.json"

        class FakeArgs:
            runs_dir = str(tmp_path)
            seed = 100
            final_window = 10000
        FakeArgs.output = str(output)

        _singh_select(FakeArgs())
        assert output.exists()
        sel_data = json.loads(output.read_text())
        assert len(sel_data) == 6  # 3 opt x 2 burstiness
        for entry in sel_data:
            assert entry["selected_lr"] is not None
            # Lowest LR should win (our fake loss = lr * 1000 + ...)
            opt_lrs = sorted(lrs[entry["optimizer"]])
            assert entry["selected_lr"] == opt_lrs[0]
            assert entry["edge_flag"] is True  # lowest is at grid edge

    def test_select_reports_incomplete(self, tmp_path):
        from icl_dynamics.cli import _singh_select
        experiments = ["singh_bursty100", "singh_bursty50"]
        optimizers = ["adamw", "sgd_momentum", "muon"]
        lrs = {
            "adamw": [1e-5],
            "sgd_momentum": [1e-3],
            "muon": [1e-4],
        }
        self._make_fake_runs(tmp_path, experiments, optimizers, lrs)
        # Make one run incomplete
        for d in (tmp_path / "singh_bursty100" / "gpt_2l_64d" / "adamw").rglob("train.jsonl"):
            rows = [json.dumps({"step": s, "loss": 1.0}) for s in range(10, 51, 10)]
            d.write_text("\n".join(rows) + "\n")  # only 50/100 steps

        output = tmp_path / "selection.json"

        class FakeArgs:
            runs_dir = str(tmp_path)
            seed = 100
            final_window = 10000
        FakeArgs.output = str(output)

        selection = _singh_select(FakeArgs())
        adamw_100 = [s for s in selection if s["optimizer"] == "adamw" and s["p_bursty"] == 1.0]
        assert len(adamw_100) == 1
        assert adamw_100[0]["selected_lr"] is None  # no valid runs

    def test_select_reports_diverged_distinct_from_incomplete(self, tmp_path):
        from icl_dynamics.cli import _singh_select
        experiments = ["singh_bursty100", "singh_bursty50"]
        optimizers = ["adamw", "sgd_momentum", "muon"]
        lrs = {"adamw": [1e-5], "sgd_momentum": [1e-3], "muon": [1e-4]}
        self._make_fake_runs(tmp_path, experiments, optimizers, lrs)
        # Mark one run as diverged
        for d in (tmp_path / "singh_bursty100" / "gpt_2l_64d" / "adamw").rglob("config.json"):
            status_path = d.parent / "status.json"
            status_path.write_text(json.dumps({"status": "diverged", "step": 50}))

        output = tmp_path / "selection.json"

        class FakeArgs:
            runs_dir = str(tmp_path)
            seed = 100
            final_window = 10000
        FakeArgs.output = str(output)

        selection = _singh_select(FakeArgs())
        adamw_100 = [s for s in selection if s["optimizer"] == "adamw" and s["p_bursty"] == 1.0]
        assert len(adamw_100) == 1
        assert adamw_100[0]["selected_lr"] is None
        assert any(t["status"] == "diverged" for t in adamw_100[0].get("trials", []))


# =========================================================================
# 13. Launcher action decisions and dry-run counts
# =========================================================================


class TestSinghLauncher:
    def _make_run_dir(self, path, status, max_steps=100):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        cfg = {"training": {"max_steps": max_steps}, "model": {"style": "singh"}}
        (path / "config.json").write_text(json.dumps(cfg))
        if status == "complete":
            rows = [json.dumps({"step": s, "loss": 1.0}) for s in range(10, max_steps + 1, 10)]
            (path / "train.jsonl").write_text("\n".join(rows) + "\n")
        elif status == "partial":
            rows = [json.dumps({"step": s, "loss": 1.0}) for s in range(10, max_steps // 2 + 1, 10)]
            (path / "train.jsonl").write_text("\n".join(rows) + "\n")
            ckpt_dir = path / "checkpoints"
            ckpt_dir.mkdir(exist_ok=True)
            (ckpt_dir / "step_000050.pt").write_text("fake")
        elif status == "diverged":
            (path / "status.json").write_text(json.dumps({"status": "diverged", "step": 30}))
            rows = [json.dumps({"step": 30, "loss": float("nan"), "diverged": True})]
            (path / "train.jsonl").write_text("\n".join(rows) + "\n")
        # "absent" = don't create

    def test_action_complete(self, tmp_path):
        from icl_dynamics.cli import _run_status
        from icl_dynamics.singh_launcher import _decide_action
        d = tmp_path / "complete_run"
        self._make_run_dir(d, "complete")
        assert _run_status(d) == "complete"
        action, detail = _decide_action(d, 100)
        assert action == "skip"
        assert detail == "complete"

    def test_action_partial(self, tmp_path):
        from icl_dynamics.cli import _run_status
        from icl_dynamics.singh_launcher import _decide_action
        d = tmp_path / "partial_run"
        self._make_run_dir(d, "partial")
        assert _run_status(d) == "partial"
        action, detail = _decide_action(d, 100)
        assert action == "resume"
        assert "step_000050" in detail

    def test_action_diverged(self, tmp_path):
        from icl_dynamics.cli import _run_status
        from icl_dynamics.singh_launcher import _decide_action
        d = tmp_path / "diverged_run"
        self._make_run_dir(d, "diverged")
        assert _run_status(d) == "diverged"
        action, detail = _decide_action(d, 100)
        assert action == "skip"
        assert detail == "diverged"

    def test_action_absent(self, tmp_path):
        from icl_dynamics.cli import _run_status
        from icl_dynamics.singh_launcher import _decide_action
        d = tmp_path / "nonexistent"
        assert _run_status(d) == "absent"
        action, detail = _decide_action(d, 100)
        assert action == "train"
        assert detail == "new"

    def test_sweep_dry_run_48_jobs(self):
        from icl_dynamics.singh_launcher import _build_sweep_jobs
        jobs = _build_sweep_jobs(seed=100)
        assert len(jobs) == 48  # 8 LRs x 3 optimizers x 2 experiments

    def test_final_dry_run_18_jobs(self, tmp_path):
        from icl_dynamics.singh_launcher import _build_final_jobs
        from icl_dynamics.data.omniglot import atomic_json
        sel = []
        for opt in ["adamw", "sgd_momentum", "muon"]:
            for pb in [1.0, 0.5]:
                sel.append({"optimizer": opt, "p_bursty": pb, "selected_lr": 1e-4})
        sel_path = tmp_path / "selection.json"
        atomic_json(sel_path, sel)
        jobs = _build_final_jobs(str(sel_path))
        assert len(jobs) == 18  # 3 seeds x 3 optimizers x 2 experiments

    def test_final_refuses_incomplete_selection(self, tmp_path):
        from icl_dynamics.singh_launcher import _build_final_jobs
        from icl_dynamics.data.omniglot import atomic_json
        sel = [{"optimizer": "adamw", "p_bursty": 1.0, "selected_lr": 1e-4}]
        sel_path = tmp_path / "selection.json"
        atomic_json(sel_path, sel)
        with pytest.raises(SystemExit):
            _build_final_jobs(str(sel_path))


def test_jobs_file_stage_dry_run(tmp_path, monkeypatch):
    import json as _json
    from icl_dynamics.singh_launcher import run_launcher

    spec = [dict(experiment="singh_bursty100", optimizer="muon", lr=1e-3, seed=0),
            dict(experiment="singh_bursty50", optimizer="adamw", lr=3e-6, seed=2)]
    path = tmp_path / "jobs.json"
    path.write_text(_json.dumps(spec))
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    plan = run_launcher("jobs", jobs_file=str(path), n_gpus=2, dry_run=True, log_dir=tmp_path / "logs")
    assert [(j["optimizer"], j["lr"], j["seed"]) for j, _, _ in plan] == [("muon", 1e-3, 0), ("adamw", 3e-6, 2)]


# =========================================================================
# 14. Control-LR override
# =========================================================================


class TestControlLR:
    def test_control_lr_overrides_param_group(self):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=100)
        cfg = load_config("configs/optimizers/adamw.yaml")["optimizer"]
        cfg["control"]["lr"] = 1e-5
        bundle = build_singh_optimizers(model, cfg)
        control_opt = bundle.optimizers[1]
        assert control_opt.param_groups[0]["lr"] == 1e-5

    def test_control_lr_does_not_affect_treatment(self):
        model = SinghClassifier({"width": 64, "heads": 8, "layers": 2}, n_labels=100)
        cfg = load_config("configs/optimizers/adamw.yaml")["optimizer"]
        cfg["lr"] = 1e-3
        cfg["control"]["lr"] = 1e-5
        bundle = build_singh_optimizers(model, cfg)
        treatment_opt = bundle.optimizers[0]
        assert treatment_opt.param_groups[0]["lr"] == 1e-3

    def test_no_control_lr_preserves_run_dir(self, monkeypatch):
        from icl_dynamics.singh_launcher import _resolve_run_dir
        monkeypatch.chdir(Path(__file__).resolve().parents[1])
        rd_before, _ = _resolve_run_dir("drawer_bursty50", "adamw", 1e-3, 0)
        rd_after, _ = _resolve_run_dir("drawer_bursty50", "adamw", 1e-3, 0, control_lr=None)
        assert rd_before == rd_after

    def test_different_control_lr_different_run_dir(self, monkeypatch):
        from icl_dynamics.singh_launcher import _resolve_run_dir
        monkeypatch.chdir(Path(__file__).resolve().parents[1])
        rd_a, _ = _resolve_run_dir("drawer_bursty50", "adamw", 1e-3, 0, control_lr=1e-4)
        rd_b, _ = _resolve_run_dir("drawer_bursty50", "adamw", 1e-3, 0, control_lr=3e-4)
        assert rd_a != rd_b

    def test_control_lr_differs_from_default(self, monkeypatch):
        from icl_dynamics.singh_launcher import _resolve_run_dir
        monkeypatch.chdir(Path(__file__).resolve().parents[1])
        rd_default, _ = _resolve_run_dir("drawer_bursty50", "adamw", 1e-3, 0)
        rd_custom, _ = _resolve_run_dir("drawer_bursty50", "adamw", 1e-3, 0, control_lr=1e-5)
        assert rd_default != rd_custom

    def test_lr2d_jobs_32_unique_run_dirs(self, monkeypatch):
        from icl_dynamics.singh_launcher import _build_file_jobs
        monkeypatch.chdir(Path(__file__).resolve().parents[1])
        jobs = _build_file_jobs("configs/drawer50_lr2d_jobs.json")
        assert len(jobs) == 32
        run_dirs = [str(j["run_dir"]) for j in jobs]
        assert len(set(run_dirs)) == 32

    def test_lr2d_jobs_all_have_control_lr(self, monkeypatch):
        from icl_dynamics.singh_launcher import _build_file_jobs
        monkeypatch.chdir(Path(__file__).resolve().parents[1])
        jobs = _build_file_jobs("configs/drawer50_lr2d_jobs.json")
        for job in jobs:
            assert "control_lr" in job

    def test_existing_jobs_unchanged(self, monkeypatch):
        from icl_dynamics.singh_launcher import _build_file_jobs
        monkeypatch.chdir(Path(__file__).resolve().parents[1])
        jobs = _build_file_jobs("configs/drawer50_adamw_jobs.json")
        for job in jobs:
            assert "control_lr" not in job

    def test_job_command_includes_control_lr(self):
        from icl_dynamics.singh_launcher import _job_command
        job = dict(experiment="drawer_bursty50", optimizer="adamw", lr=1e-3,
                   seed=0, run_dir="/tmp/test", max_steps=100, control_lr=1e-4)
        cmd = _job_command(job, "train")
        assert "--control-lr" in cmd
        idx = cmd.index("--control-lr")
        assert cmd[idx + 1] == "0.0001"

    def test_job_command_no_control_lr_when_absent(self):
        from icl_dynamics.singh_launcher import _job_command
        job = dict(experiment="drawer_bursty50", optimizer="adamw", lr=1e-3,
                   seed=0, run_dir="/tmp/test", max_steps=100)
        cmd = _job_command(job, "train")
        assert "--control-lr" not in cmd

    def test_job_label_includes_control_lr(self):
        from icl_dynamics.singh_launcher import _job_label
        job = dict(experiment="drawer_bursty50", optimizer="adamw", lr=1e-3,
                   seed=0, control_lr=1e-4)
        label = _job_label(job)
        assert "clr" in label

    def test_job_label_no_control_lr_when_absent(self):
        from icl_dynamics.singh_launcher import _job_label
        job = dict(experiment="drawer_bursty50", optimizer="adamw", lr=1e-3, seed=0)
        label = _job_label(job)
        assert "clr" not in label
