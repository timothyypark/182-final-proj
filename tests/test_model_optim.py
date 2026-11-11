import copy

import pytest
import torch
from torch.nn import functional as F

from icl_dynamics.config import load_config, merge
from icl_dynamics.data.episodes import materialize, training_records
from icl_dynamics.models.classifier import Classifier
from icl_dynamics.models.transformer import CausalTransformer
from icl_dynamics.optim.groups import parameter_groups
from icl_dynamics.training.runner import initialize


def test_tokens_and_target_exclusion(data, config):
    model = Classifier(config["model"], data.n_labels).eval()
    batch = materialize(data, training_records(data, 0, 0, 2, 1))
    with torch.no_grad():
        tokens = model.embed(batch.images, batch.context_labels)
        assert tokens.shape == (2, 17, 64)
        assert torch.equal(tokens[:, 1::2], model.label_embedding(batch.context_labels))
        output = model(batch.images, batch.context_labels)
        batch.targets.fill_(999)
        assert torch.equal(output, model(batch.images, batch.context_labels))
        assert output.shape == (2, 1055)
        assert torch.equal(
            model(batch.images, batch.context_labels, no_context=True),
            model(batch.images, batch.context_labels.flip(1), no_context=True),
        )


@pytest.mark.parametrize("layers", [3, 6, 12])
def test_causal_attention(layers):
    model = CausalTransformer(layers=layers).eval()
    tokens = torch.randn(2, 17, 64)
    changed = tokens.clone()
    changed[:, 9:] = torch.randn_like(changed[:, 9:]) * 10
    with torch.no_grad():
        before, after = model(tokens), model(changed)
    torch.testing.assert_close(before[:, :9], after[:, :9], rtol=0, atol=0)
    assert not torch.equal(before[:, 9:], after[:, 9:])


@pytest.mark.parametrize("optimizer", ["adamw", "sgd_momentum", "muon"])
def test_grouping_updates_and_state(data, config, optimizer):
    config = merge(config, load_config(f"configs/optimizers/{optimizer}.yaml"))
    model, bundle, schedulers, scaler = initialize(config, data.n_labels)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    treatment, control, manifest = parameter_groups(model)
    assert len(treatment) == 4 * config["model"]["layers"]
    assert all(r["name"].startswith("transformer.blocks.") for r in manifest if r["group"] == "treatment")
    assert len(treatment) + len(control) == len(list(model.parameters()))
    batch = materialize(data, training_records(data, 3, 0, 2, 1))
    loss = F.cross_entropy(model(batch.images, batch.context_labels), batch.targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.encoder.stem[0].weight.grad.abs().sum() > 0
    assert model.transformer.blocks[0].attention.qkv.weight.grad.abs().sum() > 0
    bundle.step()
    for name in (
        "encoder.stem.0.weight",
        "transformer.blocks.0.attention.qkv.weight",
        "label_embedding.weight",
        "head.weight",
    ):
        assert not torch.equal(model.state_dict()[name], initial[name])
    states = copy.deepcopy(bundle.state_dict())
    _, restored, _, _ = initialize(config, data.n_labels)
    restored.load_state_dict(states)
    assert restored.state_dict()[0]["param_groups"] == states[0]["param_groups"]


def test_shared_initializations(data, config):
    states, controls, batches = [], [], []
    for optimizer in ["adamw", "sgd_momentum", "muon"]:
        cfg = merge(config, load_config(f"configs/optimizers/{optimizer}.yaml"))
        model, bundle, _, _ = initialize(cfg, data.n_labels)
        states.append(model.state_dict())
        controls.append(bundle.optimizers[1].defaults)
        batches.append(training_records(data, cfg["seeds"]["data"], 17, 4, cfg["training"]["p_bursty"]))
    assert controls[0] == controls[1] == controls[2]
    assert batches[0] == batches[1] == batches[2]
    assert all(torch.equal(states[0][key], s[key]) for s in states[1:] for key in states[0])


def test_tiny_real_dataset_overfits(data, config):
    config["training"]["warmup_steps"] = 0
    config["optimizer"]["lr"] = config["optimizer"]["control"]["lr"] = 0.003
    model, bundle, _, _ = initialize(config, data.n_labels)
    batch = materialize(data, training_records(data, 8, 0, 2, 1))
    initial = None
    for _ in range(100):
        bundle.zero_grad()
        logits = model(batch.images, batch.context_labels)
        loss = F.cross_entropy(logits, batch.targets)
        if initial is None:
            initial = loss.item()
        loss.backward()
        bundle.step()
    assert loss.item() < initial * 0.1
    assert (logits.argmax(-1) == batch.targets).all()
