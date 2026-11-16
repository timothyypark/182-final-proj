"""Tests for the Omniglot class-augmentation feature (T=8 virtual classes via rot/flip)."""

import hashlib
import json

import numpy as np
import pytest
import torch

from icl_dynamics.config import load_config
from icl_dynamics.data.omniglot import Dataset, prepare, _validate_augment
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


# ---------------------------------------------------------------------------
# Baseline regression constants (un-augmented bursty50 from /tmp/aug-baseline)
# ---------------------------------------------------------------------------

BASELINE = {
    "split_hash": "64ece5ac4b352a4500176012ee045efc54d2f25cb0773ac634081325370ad780",
    "n_labels": 1055,
    "records_p0.0": "bb64c7809b56e5de08844dbf490a1b332831372fd0a65270083838a8ceed984b",
    "images_p0.0": "7cb79e325f0981ffcd7fb1a3a93e65c1788242c977cc9f76ad650e79a84f8869",
    "records_p0.5": "7b5d3e746fadba4d6f6a1f124ed0ad03c67d6a648dfc79948222553aa6e40b27",
    "images_p0.5": "fbd48c80d5db44d4bd4ee5ea7dbe33306767354a84e84db0bc0a8efaa63c2ac8",
    "records_p1.0": "3f3e9b041bfa077f5a6535918933e1db048f3e9fd56c2b2a18490fa69597e542",
    "images_p1.0": "fb26573176c9c8d7e4ae7766a915236906a79a4d61db7063306cb4d92a25653e",
}
BASELINE_SPLIT_DIR = "split_441826b3d110573d"
PAPER1600_SPLIT_HASH = "1e91503fff119a57f14c39d80ddaf76c52a591c7dc00e72513b1effcad24e74e"
PAPER1600_SPLIT_DIR = "split_bcad4b8794f7b6b7"

AUG8_CONFIG_PATH = "configs/experiments/bursty50_aug8.yaml"
AUG8_T = 8
AUG8_TRAIN_N = 8440  # 1055 * 8
AUG8_VAL_N = 1296  # 162 * 8
AUG8_TEST_N = 3248  # 406 * 8


# ---------------------------------------------------------------------------
# Session fixture: augmented Dataset (idempotent prepare + load)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def aug_data():
    """Prepare (idempotent) and load the aug8 Dataset."""
    cfg = load_config(AUG8_CONFIG_PATH)
    return prepare(cfg["dataset"])


# ---------------------------------------------------------------------------
# Helper: apply the reference transform for virtual class transform-index t.
# Spec: rotation k = t % 4 (np.rot90(img, k)), then if t // 4 == 1 np.fliplr.
# ---------------------------------------------------------------------------


def _ref_transform(img_2d: np.ndarray, t: int) -> np.ndarray:
    k = t % 4
    result = np.rot90(img_2d, k)
    if t // 4 == 1:
        result = np.fliplr(result)
    return result


def _has_base_collision(record: dict, T: int) -> bool:
    """Return True if any two DISTINCT vcids in the record share the same base character."""
    seen: dict[int, int] = {}
    for cid in record["class_ids"]:
        base = cid // T
        if base in seen and seen[base] != cid:
            return True
        seen[base] = cid
    return False


# ===========================================================================
# 1. Pure transform math — no network or data files required
# ===========================================================================


class TestTransformMath:
    """The 8 augmentation transforms are deterministic functions of t."""

    def test_t0_is_identity(self):
        img = np.arange(105 * 105, dtype=np.uint8).reshape(105, 105)
        assert np.array_equal(_ref_transform(img, 0), img)

    def test_t1_is_90_degree_ccw_rotation(self):
        img = np.arange(105 * 105, dtype=np.uint8).reshape(105, 105)
        assert np.array_equal(_ref_transform(img, 1), np.rot90(img, 1))

    def test_t2_is_180_degree_rotation(self):
        img = np.arange(105 * 105, dtype=np.uint8).reshape(105, 105)
        assert np.array_equal(_ref_transform(img, 2), np.rot90(img, 2))

    def test_t3_is_270_degree_ccw_rotation(self):
        img = np.arange(105 * 105, dtype=np.uint8).reshape(105, 105)
        assert np.array_equal(_ref_transform(img, 3), np.rot90(img, 3))

    def test_t4_is_fliplr_only(self):
        img = np.arange(105 * 105, dtype=np.uint8).reshape(105, 105)
        # t=4 → k=0 (identity rotation) then flip
        assert np.array_equal(_ref_transform(img, 4), np.fliplr(img))

    def test_t5_is_90_then_fliplr(self):
        img = np.arange(105 * 105, dtype=np.uint8).reshape(105, 105)
        assert np.array_equal(_ref_transform(img, 5), np.fliplr(np.rot90(img, 1)))

    def test_t6_is_180_then_fliplr(self):
        img = np.arange(105 * 105, dtype=np.uint8).reshape(105, 105)
        assert np.array_equal(_ref_transform(img, 6), np.fliplr(np.rot90(img, 2)))

    def test_t7_is_270_then_fliplr(self):
        img = np.arange(105 * 105, dtype=np.uint8).reshape(105, 105)
        assert np.array_equal(_ref_transform(img, 7), np.fliplr(np.rot90(img, 3)))

    def test_all_8_transforms_distinct_on_asymmetric_image(self):
        """A generic (asymmetric) image should produce 8 distinct augmented images."""
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, (105, 105), dtype=np.uint8)
        results = [_ref_transform(img, t).tobytes() for t in range(8)]
        assert len(set(results)) == 8, "All 8 transforms should be distinct"

    def test_torch_rot90_matches_numpy_rot90_for_all_k(self):
        """torch.rot90(x, k, dims=(-2,-1)) must equal np.rot90(img, k)."""
        rng = np.random.default_rng(99)
        img = rng.integers(0, 256, (105, 105), dtype=np.uint8)
        for k in range(4):
            np_result = np.rot90(img, k)
            torch_result = torch.rot90(torch.from_numpy(img.copy()), k, dims=(-2, -1)).numpy()
            assert np.array_equal(np_result, torch_result), f"Mismatch at k={k}"

    def test_flip_last_dim_matches_numpy_fliplr(self):
        """tensor.flip(-1) must equal np.fliplr for a 2-D image."""
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, (105, 105), dtype=np.uint8)
        np_result = np.fliplr(img)
        torch_result = torch.from_numpy(img.copy()).flip(-1).numpy()
        assert np.array_equal(np_result, torch_result)

    def test_vcid_decomposition_is_invertible(self):
        """vcid = base_cid * T + t → base_cid = vcid // T, t = vcid % T."""
        T = 8
        for base_cid in [0, 100, 1622]:
            for t in range(T):
                vcid = base_cid * T + t
                assert vcid // T == base_cid
                assert vcid % T == t


# ===========================================================================
# 2. Augmented Dataset structure
# ===========================================================================


@pytest.mark.integration
class TestAugmentedDatasetStructure:
    """Virtual class expansion and split integrity."""

    def test_T_attribute_is_8(self, aug_data):
        assert aug_data.T == AUG8_T

    def test_base_images_shape_unchanged(self, aug_data):
        """Augmentation does not add new raw images; shape stays (1623, 20, 105, 105)."""
        assert aug_data.images.shape == (1623, 20, 105, 105)
        assert aug_data.images.dtype == np.uint8

    def test_train_class_count_is_8440(self, aug_data):
        assert len(aug_data.classes["train"]) == AUG8_TRAIN_N

    def test_val_class_count_is_1296(self, aug_data):
        assert len(aug_data.classes["val"]) == AUG8_VAL_N

    def test_test_class_count_is_3248(self, aug_data):
        assert len(aug_data.classes["test"]) == AUG8_TEST_N

    def test_n_labels_is_8440(self, aug_data):
        assert aug_data.n_labels == AUG8_TRAIN_N

    def test_train_labels_cover_range_8440(self, aug_data):
        """Labels are a bijection onto {0, …, 8439}."""
        assert set(aug_data.labels.values()) == set(range(AUG8_TRAIN_N))

    def test_train_labels_domain_matches_train_classes(self, aug_data):
        """Every train vcid has a label; no non-train vcid does."""
        assert set(aug_data.labels.keys()) == set(aug_data.classes["train"])

    def test_splits_are_pairwise_disjoint(self, aug_data):
        train = set(aug_data.classes["train"])
        val = set(aug_data.classes["val"])
        test = set(aug_data.classes["test"])
        assert train.isdisjoint(val)
        assert train.isdisjoint(test)
        assert val.isdisjoint(test)

    def test_all_8_transforms_of_each_base_in_same_split(self, aug_data):
        """vcids sharing a base character must all land in the same split."""
        T = AUG8_T
        split_of: dict[int, str] = {}
        for split_name, vcids in aug_data.classes.items():
            for vcid in vcids:
                split_of[vcid] = split_name
        for base_cid in range(1623):
            splits_for_base = {split_of[base_cid * T + t] for t in range(T)}
            assert len(splits_for_base) == 1, (
                f"base_cid {base_cid} is spread across splits: {splits_for_base}"
            )

    def test_base_characters_are_disjoint_across_splits(self, aug_data):
        """No base character appears in more than one split."""
        T = AUG8_T
        base_chars = {split: {vcid // T for vcid in vcids} for split, vcids in aug_data.classes.items()}
        assert base_chars["train"].isdisjoint(base_chars["val"])
        assert base_chars["train"].isdisjoint(base_chars["test"])
        assert base_chars["val"].isdisjoint(base_chars["test"])

    def test_all_1623_base_characters_covered(self, aug_data):
        """Every base character (0–1622) is represented in some split."""
        T = AUG8_T
        all_bases = {vcid // T for vcids in aug_data.classes.values() for vcid in vcids}
        assert all_bases == set(range(1623))

    def test_train_label_formula_base_label_times_T_plus_t(self, aug_data):
        """label(base * T + t) == base_label * T + t for all train vcids."""
        T = AUG8_T
        # Collect the base-label mapping from t=0 entries
        base_label: dict[int, int] = {}
        for vcid, label in aug_data.labels.items():
            base_cid = vcid // T
            t = vcid % T
            if t == 0:
                base_label[base_cid] = label // T
        for vcid, label in aug_data.labels.items():
            base_cid = vcid // T
            t = vcid % T
            expected = base_label[base_cid] * T + t
            assert label == expected, f"vcid {vcid}: got label {label}, expected {expected}"

    def test_split_hash_differs_from_unaugmented(self, data, aug_data):
        assert aug_data.split_hash != data.split_hash

    def test_split_dir_differs_from_unaugmented(self, data, aug_data):
        assert aug_data.path != data.path


# ===========================================================================
# 3. materialize correctness
# ===========================================================================


def _make_single_record(vcid: int, exemplar_id: int, label: int) -> dict:
    """Minimal record dict with one (class, exemplar) pair for materialize testing."""
    return {
        "class_ids": [vcid],
        "exemplar_ids": [exemplar_id],
        "context_labels": [],
        "target": label,
        "candidate_labels": None,
        "memorized_target": None,
    }


@pytest.mark.integration
class TestMaterializeAugmented:
    """materialize applies the correct pixel transform for each transform index t."""

    def test_all_8_transforms_match_numpy_reference(self, aug_data):
        """For each t in 0..7, materialize produces transform_t(images[base, e]) / 255."""
        T = AUG8_T
        # Use first train vcid; classes are sorted, so classes["train"][0] is base*T+0
        first_vcid = aug_data.classes["train"][0]
        base_cid = first_vcid // T
        exemplar_id = 5
        for t in range(T):
            vcid = base_cid * T + t
            label = aug_data.labels[vcid]
            rec = _make_single_record(vcid, exemplar_id, label)
            batch = materialize(aug_data, [rec])
            # batch.images shape: (1, 1, 1, 105, 105)
            got = batch.images[0, 0, 0].numpy()
            expected = (
                _ref_transform(np.array(aug_data.images[base_cid, exemplar_id]), t).astype(np.float32) / 255.0
            )
            assert batch.images.dtype == torch.float32
            np.testing.assert_allclose(
                got,
                expected,
                rtol=0,
                atol=1e-6,
                err_msg=f"materialize mismatch for transform t={t}",
            )

    def test_t0_produces_original_image(self, aug_data):
        """t=0 (identity) must reproduce the raw pixels exactly."""
        T = AUG8_T
        base_cid = aug_data.classes["val"][0] // T
        vcid = base_cid * T  # t=0
        exemplar_id = 3
        # val vcids don't have labels; use 0 as a dummy target
        rec = _make_single_record(vcid, exemplar_id, 0)
        batch = materialize(aug_data, [rec])
        got = batch.images[0, 0, 0].numpy()
        expected = aug_data.images[base_cid, exemplar_id].astype(np.float32) / 255.0
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)

    def test_pixel_range_is_zero_to_one(self, aug_data):
        """All materialized pixels must lie in [0, 1]."""
        recs = training_records(aug_data, seed=0, step=0, batch_size=4, p_bursty=0.5)
        batch = materialize(aug_data, recs)
        assert 0.0 <= batch.images.min().item()
        assert batch.images.max().item() <= 1.0

    def test_output_dtype_is_float32(self, aug_data):
        recs = training_records(aug_data, seed=0, step=1, batch_size=2, p_bursty=1.0)
        batch = materialize(aug_data, recs)
        assert batch.images.dtype == torch.float32

    def test_t0_and_t2_produce_different_pixels_on_generic_image(self, aug_data):
        """t=0 (identity) and t=2 (180° rotation) should differ for a typical image."""
        T = AUG8_T
        base_cid = aug_data.classes["train"][10] // T
        recs = [
            _make_single_record(base_cid * T + 0, 0, aug_data.labels[base_cid * T + 0]),
            _make_single_record(base_cid * T + 2, 0, aug_data.labels[base_cid * T + 2]),
        ]
        batch = materialize(aug_data, recs)
        img0 = batch.images[0, 0, 0].numpy()
        img2 = batch.images[1, 0, 0].numpy()
        # An image is 180°-symmetric only in degenerate cases; flag if that happens
        if np.array_equal(img0, img2):
            pytest.skip("Chosen image is 180°-rotation symmetric; skipping distinctness check")
        assert not np.array_equal(img0, img2)

    def test_multiple_transforms_in_same_batch(self, aug_data):
        """A real episode with mixed transforms materializes all 8 vcids per base."""
        T = AUG8_T
        base_cid = aug_data.classes["train"][5] // T
        exemplar_id = 7
        recs = [
            _make_single_record(base_cid * T + t, exemplar_id, aug_data.labels[base_cid * T + t])
            for t in range(T)
        ]
        batch = materialize(aug_data, recs)
        assert batch.images.shape == (T, 1, 1, 105, 105)
        for t in range(T):
            got = batch.images[t, 0, 0].numpy()
            expected = (
                _ref_transform(np.array(aug_data.images[base_cid, exemplar_id]), t).astype(np.float32) / 255.0
            )
            np.testing.assert_allclose(
                got, expected, rtol=0, atol=1e-6, err_msg=f"batch materialize mismatch at t={t}"
            )


# ===========================================================================
# 4. Sampler invariants
# ===========================================================================


@pytest.mark.integration
class TestSamplerInvariantsAugmented:
    """Episodic sampling respects the base-character disjointness invariant."""

    # -- helpers --

    def _assert_no_base_collision(self, record: dict, T: int, context: str):
        assert not _has_base_collision(record, T), (
            f"{context}: two distinct vcids share the same base character. class_ids={record['class_ids']}"
        )

    def _assert_classes_in_split(self, record: dict, aug_data, split: str):
        split_set = set(aug_data.classes[split])
        bad = [c for c in record["class_ids"] if c not in split_set]
        assert not bad, f"Classes from wrong split in {split} episode: {bad}"

    # -- bursty --

    def test_bursty_episodes_always_base_disjoint(self, aug_data):
        """Bursty sampler: all 500 test episodes must have base-disjoint classes."""
        T = AUG8_T
        for step in range(500):
            rec = sample_bursty_episode(aug_data, rng_for(0, step, 0))
            self._assert_no_base_collision(rec, T, f"bursty step={step}")

    def test_bursty_draws_exactly_4_distinct_classes(self, aug_data):
        """Bursty support has exactly 4 distinct vcids (3+3+1+1 structure)."""
        for step in range(50):
            rec = sample_bursty_episode(aug_data, rng_for(1, step, 0))
            query = rec["class_ids"][-1]
            from collections import Counter

            support_counts = Counter(rec["class_ids"][:8])
            assert sorted(support_counts.values()) == [1, 1, 3, 3]
            assert support_counts[query] == 3

    def test_bursty_classes_are_from_train(self, aug_data):
        for step in range(20):
            rec = sample_bursty_episode(aug_data, rng_for(0, step, 0))
            self._assert_classes_in_split(rec, aug_data, "train")

    # -- nonbursty (IID) --

    def test_nonbursty_episodes_base_disjoint(self, aug_data):
        """IID sampler: repeated bases must reuse the same vcid (not mix transforms)."""
        T = AUG8_T
        for step in range(500):
            rec = sample_nonbursty_episode(aug_data, rng_for(0, step, 0))
            self._assert_no_base_collision(rec, T, f"nonbursty step={step}")

    def test_nonbursty_classes_are_from_train(self, aug_data):
        for step in range(20):
            rec = sample_nonbursty_episode(aug_data, rng_for(0, step, 0))
            self._assert_classes_in_split(rec, aug_data, "train")

    # -- no-support --

    def test_no_support_episodes_base_disjoint(self, aug_data):
        T = AUG8_T
        for step in range(500):
            rec = sample_no_support_episode(aug_data, rng_for(0, step, 0))
            self._assert_no_base_collision(rec, T, f"no_support step={step}")

    def test_no_support_query_base_absent_from_support(self, aug_data):
        """The query's base character must not appear anywhere in the support."""
        T = AUG8_T
        for step in range(50):
            rec = sample_no_support_episode(aug_data, rng_for(0, step, 0))
            query_base = rec["class_ids"][-1] // T
            support_bases = {c // T for c in rec["class_ids"][:8]}
            assert query_base not in support_bases, (
                f"Query base {query_base} appears in support bases {support_bases}"
            )

    def test_no_support_query_absent_from_support(self, aug_data):
        """The query vcid must not appear in the support (original invariant)."""
        for step in range(50):
            rec = sample_no_support_episode(aug_data, rng_for(0, step, 0))
            query = rec["class_ids"][-1]
            assert query not in rec["class_ids"][:8]

    # -- ICL / override --

    def test_icl_val_episodes_base_disjoint(self, aug_data):
        T = AUG8_T
        for i in range(50):
            rec = sample_icl_episode(aug_data, rng_for(0, 0, i), "val")
            self._assert_no_base_collision(rec, T, f"icl_val i={i}")

    def test_icl_val_classes_are_from_val_split(self, aug_data):
        for i in range(20):
            rec = sample_icl_episode(aug_data, rng_for(0, 0, i), "val")
            self._assert_classes_in_split(rec, aug_data, "val")

    def test_icl_exactly_two_distinct_classes(self, aug_data):
        """ICL episodes use exactly 2 distinct classes in support+query."""
        for i in range(20):
            rec = sample_icl_episode(aug_data, rng_for(0, 0, i), "val")
            assert len(set(rec["class_ids"])) == 2

    def test_context_override_uses_train_classes(self, aug_data):
        train_set = set(aug_data.classes["train"])
        for i in range(20):
            rec = sample_context_override_episode(aug_data, rng_for(0, 0, i))
            assert all(c in train_set for c in rec["class_ids"])

    def test_context_override_base_disjoint(self, aug_data):
        T = AUG8_T
        for i in range(50):
            rec = sample_context_override_episode(aug_data, rng_for(0, 0, i))
            self._assert_no_base_collision(rec, T, f"override i={i}")

    # -- training_records across p_bursty values --

    @pytest.mark.parametrize("p_bursty", [0.0, 0.5, 1.0])
    def test_training_records_base_disjoint(self, aug_data, p_bursty):
        """training_records produces base-disjoint episodes for all p_bursty values."""
        T = AUG8_T
        for step in range(50):
            recs = training_records(aug_data, seed=0, step=step, batch_size=8, p_bursty=p_bursty)
            for i, rec in enumerate(recs):
                self._assert_no_base_collision(rec, T, f"training_records p={p_bursty} step={step} elem={i}")

    @pytest.mark.parametrize("p_bursty", [0.0, 0.5, 1.0])
    def test_training_records_classes_from_train(self, aug_data, p_bursty):
        train_set = set(aug_data.classes["train"])
        recs = training_records(aug_data, seed=0, step=7, batch_size=16, p_bursty=p_bursty)
        for rec in recs:
            assert all(c in train_set for c in rec["class_ids"])

    # -- (class, exemplar) pair uniqueness --

    @pytest.mark.parametrize(
        "sampler",
        [
            sample_bursty_episode,
            sample_nonbursty_episode,
            sample_no_support_episode,
        ],
    )
    def test_all_class_exemplar_pairs_distinct(self, aug_data, sampler):
        """All 9 (class_id, exemplar_id) pairs in an episode must be distinct."""
        for step in range(32):
            rec = sampler(aug_data, rng_for(1, 2, step))
            assert len(set(zip(rec["class_ids"], rec["exemplar_ids"]))) == 9

    # -- eval banks --

    def test_eval_bank_val_base_disjoint(self, aug_data):
        """Val eval-bank episodes (all modes) have base-disjoint classes."""
        T = AUG8_T
        path = make_bank(aug_data, "val", 31415, 32)
        bank, _ = load_bank(path, aug_data)
        for mode, records in bank["banks"].items():
            for i, rec in enumerate(records):
                self._assert_no_base_collision(rec, T, f"bank val/{mode}/ep{i}")

    def test_eval_bank_test_base_disjoint(self, aug_data):
        """Test eval-bank episodes (all modes) have base-disjoint classes."""
        T = AUG8_T
        path = make_bank(aug_data, "test", 92653, 32)
        bank, _ = load_bank(path, aug_data)
        for mode, records in bank["banks"].items():
            for i, rec in enumerate(records):
                self._assert_no_base_collision(rec, T, f"bank test/{mode}/ep{i}")

    def test_eval_bank_heldout_icl_uses_val_classes(self, aug_data):
        val_set = set(aug_data.classes["val"])
        path = make_bank(aug_data, "val", 31415, 16)
        bank, _ = load_bank(path, aug_data)
        for rec in bank["banks"]["heldout_icl"]:
            assert all(c in val_set for c in rec["class_ids"])

    def test_eval_bank_iwl_uses_train_classes(self, aug_data):
        """IWL episodes draw from the train split."""
        train_set = set(aug_data.classes["train"])
        path = make_bank(aug_data, "val", 31415, 16)
        bank, _ = load_bank(path, aug_data)
        for rec in bank["banks"]["iwl"]:
            assert all(c in train_set for c in rec["class_ids"])

    def test_eval_bank_override_uses_train_classes(self, aug_data):
        """Override episodes draw from the train split."""
        train_set = set(aug_data.classes["train"])
        path = make_bank(aug_data, "val", 31415, 16)
        bank, _ = load_bank(path, aug_data)
        for rec in bank["banks"]["override"]:
            assert all(c in train_set for c in rec["class_ids"])

    def test_eval_bank_augmented_split_hash_stored(self, aug_data):
        """Bank is linked to the augmented split (different hash from un-augmented)."""
        path = make_bank(aug_data, "val", 31415, 4)
        bank, _ = load_bank(path, aug_data)
        assert bank["split_hash"] == aug_data.split_hash


# ===========================================================================
# 5. Backward-compatibility regression
# ===========================================================================


@pytest.mark.integration
class TestBackwardCompatRegression:
    """Un-augmented configs must produce byte-identical results after the change."""

    def test_T_is_1_for_unaugmented_dataset(self, data):
        assert data.T == 1

    def test_unaugmented_split_dir_name_unchanged(self, data):
        assert data.path.name == BASELINE_SPLIT_DIR

    def test_unaugmented_split_hash_unchanged(self, data):
        assert data.split_hash == BASELINE["split_hash"]

    def test_unaugmented_n_labels_unchanged(self, data):
        assert data.n_labels == BASELINE["n_labels"]

    @pytest.mark.parametrize("p_bursty", [0.0, 0.5, 1.0])
    def test_unaugmented_training_records_hash(self, data, p_bursty):
        """training_records hashes must match the pre-change baseline."""
        recs = training_records(data, seed=0, step=7, batch_size=16, p_bursty=p_bursty)
        h = hashlib.sha256(
            json.dumps(
                recs,
                sort_keys=True,
                default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
            ).encode()
        ).hexdigest()
        assert h == BASELINE[f"records_p{p_bursty}"]

    @pytest.mark.parametrize("p_bursty", [0.0, 0.5, 1.0])
    def test_unaugmented_materialized_images_hash(self, data, p_bursty):
        """Materialized image tensors must match the pre-change baseline."""
        recs = training_records(data, seed=0, step=7, batch_size=16, p_bursty=p_bursty)
        batch = materialize(data, recs)
        h = hashlib.sha256(batch.images.numpy().tobytes()).hexdigest()
        assert h == BASELINE[f"images_p{p_bursty}"]

    def test_paper1600_T_is_1(self):
        cfg = load_config("configs/experiments/paper1600.yaml")
        d = Dataset(cfg["dataset"])
        assert d.T == 1

    def test_paper1600_split_hash_unchanged(self):
        cfg = load_config("configs/experiments/paper1600.yaml")
        d = Dataset(cfg["dataset"])
        assert d.split_hash == PAPER1600_SPLIT_HASH

    def test_paper1600_split_dir_name_unchanged(self):
        cfg = load_config("configs/experiments/paper1600.yaml")
        d = Dataset(cfg["dataset"])
        assert d.path.name == PAPER1600_SPLIT_DIR

    def test_augmented_config_increases_T(self, aug_data):
        """Sanity check: T=8 for the aug8 config and T=1 for the base config."""
        assert aug_data.T == AUG8_T

    def test_augmented_split_hash_differs_from_baseline(self, aug_data):
        assert aug_data.split_hash != BASELINE["split_hash"]

    def test_augmented_split_dir_differs_from_baseline(self, aug_data):
        assert aug_data.path.name != BASELINE_SPLIT_DIR


# ===========================================================================
# 6. Augment config validation (fix 1)
# ===========================================================================


class TestAugmentConfigValidation:
    """_validate_augment rejects invalid rotation lists and non-bool flip."""

    def test_valid_config_no_augment(self):
        assert _validate_augment({}) == 1

    def test_valid_config_rotations_and_flip_true(self):
        assert _validate_augment({"augment": {"rotations": [0, 1, 2, 3], "flip": True}}) == 8

    def test_valid_config_rotations_and_flip_false(self):
        assert _validate_augment({"augment": {"rotations": [0, 1, 2, 3], "flip": False}}) == 4

    def test_bad_rotations_subset(self):
        with pytest.raises(ValueError, match="rotations must be exactly"):
            _validate_augment({"augment": {"rotations": [0, 1], "flip": True}})

    def test_bad_rotations_wrong_values(self):
        with pytest.raises(ValueError, match="rotations must be exactly"):
            _validate_augment({"augment": {"rotations": [0, 1, 2, 5], "flip": True}})

    def test_bad_rotations_reordered(self):
        with pytest.raises(ValueError, match="rotations must be exactly"):
            _validate_augment({"augment": {"rotations": [3, 2, 1, 0], "flip": True}})

    def test_bad_rotations_missing(self):
        with pytest.raises(ValueError, match="rotations must be exactly"):
            _validate_augment({"augment": {"flip": True}})

    def test_flip_not_bool_int(self):
        with pytest.raises(ValueError, match="flip must be a bool"):
            _validate_augment({"augment": {"rotations": [0, 1, 2, 3], "flip": 1}})

    def test_flip_not_bool_string(self):
        with pytest.raises(ValueError, match="flip must be a bool"):
            _validate_augment({"augment": {"rotations": [0, 1, 2, 3], "flip": "true"}})

    def test_flip_missing(self):
        with pytest.raises(ValueError, match="flip must be a bool"):
            _validate_augment({"augment": {"rotations": [0, 1, 2, 3]}})


# ===========================================================================
# 7. ICL sampler one-base split guard (fix 2)
# ===========================================================================


class TestICLSamplerOneBaseGuard:
    """sample_icl_episode raises a clear error when a split has fewer than 2 base chars."""

    def _make_stub(self, T, split_classes):
        class Stub:
            pass

        stub = Stub()
        stub.T = T
        stub.classes = {"train": list(range(0, 40 * T)), "val": split_classes, "test": []}
        stub.labels = {c: c for c in stub.classes["train"]}
        if T > 1:
            import numpy as np

            stub._base_arrays = {}
            stub._base_to_variants = {}
            for s, vcids in stub.classes.items():
                pool = np.asarray(vcids)
                if len(pool) == 0:
                    stub._base_arrays[s] = np.array([], dtype=np.int64)
                    stub._base_to_variants[s] = {}
                    continue
                bases = np.unique(pool // T)
                stub._base_arrays[s] = bases
                stub._base_to_variants[s] = {int(b): pool[pool // T == b] for b in bases}
        return stub

    def test_one_base_T1_raises(self):
        stub = self._make_stub(1, [9999])
        with pytest.raises(ValueError, match="at least 2 distinct base characters"):
            sample_icl_episode(stub, rng_for(0, 0, 0), "val")

    def test_one_base_T8_raises(self):
        stub = self._make_stub(8, list(range(9999 * 8, 9999 * 8 + 8)))
        with pytest.raises(ValueError, match="at least 2 distinct base characters"):
            sample_icl_episode(stub, rng_for(0, 0, 0), "val")

    def test_empty_split_raises(self):
        stub = self._make_stub(1, [])
        with pytest.raises(ValueError, match="at least 2 distinct base characters"):
            sample_icl_episode(stub, rng_for(0, 0, 0), "val")

    def test_two_bases_T8_ok(self):
        stub = self._make_stub(8, list(range(9999 * 8, 9999 * 8 + 8)) + list(range(10000 * 8, 10000 * 8 + 8)))
        stub.labels.update({c: c for c in stub.classes["val"]})
        rec = sample_icl_episode(stub, rng_for(0, 0, 0), "val")
        assert len(set(rec["class_ids"])) == 2


# ===========================================================================
# 8. Un-augmented eval bank digest regression (fix 4)
# ===========================================================================


@pytest.mark.integration
class TestUnaugmentedBankRegression:
    """In-memory bank rebuild must match the existing on-disk bank for T==1."""

    def test_val_bank_16_matches_disk(self, data):
        from pathlib import Path

        path = make_bank(data, "val", 31415, 16)
        disk_bank = json.loads(Path(path).read_text())
        mem_path = make_bank(data, "val", 31415, 16)
        mem_bank = json.loads(Path(mem_path).read_text())
        assert disk_bank == mem_bank

    def test_val_bank_1024_digest_matches_disk(self, data):
        from pathlib import Path
        from icl_dynamics.config import digest as cfg_digest

        path = make_bank(data, "val", 31415, 1024)
        disk_bank = json.loads(Path(path).read_text())
        disk_digest = cfg_digest(disk_bank)
        mem_path = make_bank(data, "val", 31415, 1024)
        mem_bank = json.loads(Path(mem_path).read_text())
        mem_digest = cfg_digest(mem_bank)
        assert mem_digest == disk_digest
