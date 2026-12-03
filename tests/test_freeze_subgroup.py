"""Tests for subgroup freeze: freezing a subset of control parameters."""

import copy

import torch
from torch.nn import functional as F

import pytest

from icl_dynamics.config import load_config
from icl_dynamics.models.singh_transformer import SinghClassifier
from icl_dynamics.optim.factory import build_singh_optimizers
from icl_dynamics.optim.singh_groups import singh_parameter_groups
from icl_dynamics.training.singh_runner import (
    _setup_subgroup_freeze,
    _param_matches_subgroup,
    FREEZE_SUBGROUPS,
    ALL_FREEZE_GROUPS,
)


N_LABELS = 100
MODEL_CFG = {"width": 64, "heads": 8, "layers": 2}


def _make_bundle():
    model = SinghClassifier(MODEL_CFG, n_labels=N_LABELS)
    cfg = load_config("configs/optimizers/adamw.yaml")["optimizer"]
    cfg["lr"] = 1e-3
    cfg["control"]["lr"] = 3e-4
    bundle = build_singh_optimizers(model, cfg)
    return model, bundle


def _snapshot(model):
    return {n: p.clone() for n, p in model.named_parameters()}


def _fake_step(model, bundle):
    features = torch.randn(4, 3, 512)
    ctx_labels = torch.randint(0, N_LABELS, (4, 2))
    bundle.zero_grad()
    logits = model(features, ctx_labels)
    loss = F.cross_entropy(logits, torch.randint(0, N_LABELS, (4,)))
    loss.backward()
    bundle.step()


class TestSubgroupPatternMatching:
    def test_ctl_proj_matches_feature_proj(self):
        assert _param_matches_subgroup("feature_proj.weight", "ctl_proj")
        assert _param_matches_subgroup("feature_proj.bias", "ctl_proj")
        assert not _param_matches_subgroup("head.weight", "ctl_proj")

    def test_ctl_labelemb_matches_label_embedding(self):
        assert _param_matches_subgroup("label_embedding.weight", "ctl_labelemb")
        assert not _param_matches_subgroup("head.weight", "ctl_labelemb")

    def test_ctl_head_matches_head(self):
        assert _param_matches_subgroup("head.weight", "ctl_head")
        assert _param_matches_subgroup("head.bias", "ctl_head")
        assert not _param_matches_subgroup("feature_proj.weight", "ctl_head")

    def test_ctl_normpos_matches_norms_and_position(self):
        assert _param_matches_subgroup("transformer.blocks.0.norm.weight", "ctl_normpos")
        assert _param_matches_subgroup("transformer.blocks.1.norm.bias", "ctl_normpos")
        assert _param_matches_subgroup("transformer.final_norm.weight", "ctl_normpos")
        assert _param_matches_subgroup("transformer.position_embedding.weight", "ctl_normpos")
        assert not _param_matches_subgroup("head.weight", "ctl_normpos")
        assert not _param_matches_subgroup("feature_proj.weight", "ctl_normpos")

    def test_ctl_tables_matches_labelemb_and_head(self):
        assert _param_matches_subgroup("label_embedding.weight", "ctl_tables")
        assert _param_matches_subgroup("head.weight", "ctl_tables")
        assert _param_matches_subgroup("head.bias", "ctl_tables")
        assert not _param_matches_subgroup("feature_proj.weight", "ctl_tables")

    def test_treatment_params_never_match(self):
        for sg in FREEZE_SUBGROUPS:
            assert not _param_matches_subgroup("transformer.blocks.0.attention.q.weight", sg)
            assert not _param_matches_subgroup("transformer.blocks.1.attention.v.weight", sg)


class TestSubgroupFreezeSetup:
    @pytest.mark.parametrize("subgroup", FREEZE_SUBGROUPS)
    def test_setup_returns_nonempty_frozen_groups(self, subgroup):
        model, bundle = _make_bundle()
        frozen_groups = _setup_subgroup_freeze(bundle, model, subgroup)
        assert len(frozen_groups) == 1
        assert len(frozen_groups[0]["params"]) > 0

    @pytest.mark.parametrize("subgroup", FREEZE_SUBGROUPS)
    def test_setup_preserves_all_control_params(self, subgroup):
        model, bundle = _make_bundle()
        _, control_params, _ = singh_parameter_groups(model)
        control_ids_before = {id(p) for p in control_params}
        _setup_subgroup_freeze(bundle, model, subgroup)
        control_opt = bundle.optimizers[1]
        control_ids_after = set()
        for pg in control_opt.param_groups:
            for p in pg["params"]:
                control_ids_after.add(id(p))
        assert control_ids_before == control_ids_after

    @pytest.mark.parametrize("subgroup", FREEZE_SUBGROUPS)
    def test_setup_has_two_param_groups(self, subgroup):
        model, bundle = _make_bundle()
        _setup_subgroup_freeze(bundle, model, subgroup)
        assert len(bundle.optimizers[1].param_groups) == 2


class TestSubgroupFreezeTraining:
    @pytest.mark.parametrize("subgroup", FREEZE_SUBGROUPS)
    def test_frozen_params_unchanged_unfrozen_changed(self, subgroup):
        model, bundle = _make_bundle()
        frozen_groups = _setup_subgroup_freeze(bundle, model, subgroup)
        name_map = {id(p): n for n, p in model.named_parameters()}
        frozen_ids = {id(p) for pg in frozen_groups for p in pg["params"]}

        for pg in frozen_groups:
            pg["lr"] = 0.0

        snap = _snapshot(model)
        for _ in range(3):
            _fake_step(model, bundle)

        frozen_names = []
        unfrozen_control_names = []
        treatment_names = []
        for n, p in model.named_parameters():
            if id(p) in frozen_ids:
                frozen_names.append(n)
            elif _param_matches_subgroup(n, "ctl_proj") or _param_matches_subgroup(n, "ctl_labelemb") or \
                 _param_matches_subgroup(n, "ctl_head") or _param_matches_subgroup(n, "ctl_normpos"):
                unfrozen_control_names.append(n)
            else:
                treatment_names.append(n)

        for n in frozen_names:
            torch.testing.assert_close(
                snap[n], dict(model.named_parameters())[n],
                rtol=0, atol=0, msg=f"Frozen param {n} changed",
            )

        any_unfrozen_changed = False
        for n in unfrozen_control_names:
            if not torch.equal(snap[n], dict(model.named_parameters())[n]):
                any_unfrozen_changed = True
                break
        assert any_unfrozen_changed, "At least one unfrozen control param should change"

        any_treatment_changed = False
        for n in treatment_names:
            if not torch.equal(snap[n], dict(model.named_parameters())[n]):
                any_treatment_changed = True
                break
        assert any_treatment_changed, "Treatment params should still train"

    def test_freeze_at_step_1_allows_step_0(self):
        model, bundle = _make_bundle()
        frozen_groups = _setup_subgroup_freeze(bundle, model, "ctl_head")
        frozen_ids = {id(p) for pg in frozen_groups for p in pg["params"]}

        snap_before = _snapshot(model)
        _fake_step(model, bundle)
        snap_after_1 = _snapshot(model)

        for pg in frozen_groups:
            pg["lr"] = 0.0

        _fake_step(model, bundle)
        snap_after_2 = _snapshot(model)

        head_changed_in_step1 = False
        for n, p in model.named_parameters():
            if id(p) in frozen_ids:
                if not torch.equal(snap_before[n], snap_after_1[n]):
                    head_changed_in_step1 = True
                torch.testing.assert_close(
                    snap_after_1[n], snap_after_2[n],
                    rtol=0, atol=0, msg=f"Frozen param {n} changed after freeze",
                )
        assert head_changed_in_step1, "Head should have trained before freeze"


class TestFullGroupFreezeUnchanged:
    """Verify existing control/treatment freeze still works."""

    def test_control_freeze(self):
        model, bundle = _make_bundle()
        control_opt = bundle.optimizers[1]
        for pg in control_opt.param_groups:
            pg["lr"] = 0.0
        snap = _snapshot(model)
        for _ in range(3):
            _fake_step(model, bundle)
        _, control_params, _ = singh_parameter_groups(model)
        control_ids = {id(p) for p in control_params}
        for n, p in model.named_parameters():
            if id(p) in control_ids:
                torch.testing.assert_close(snap[n], p, rtol=0, atol=0)

    def test_treatment_freeze(self):
        model, bundle = _make_bundle()
        treatment_opt = bundle.optimizers[0]
        for pg in treatment_opt.param_groups:
            pg["lr"] = 0.0
        snap = _snapshot(model)
        for _ in range(3):
            _fake_step(model, bundle)
        _, _, manifest = singh_parameter_groups(model)
        treatment_names = {r["name"] for r in manifest if r["group"] == "treatment"}
        for n, p in model.named_parameters():
            if n in treatment_names:
                torch.testing.assert_close(snap[n], p, rtol=0, atol=0)
