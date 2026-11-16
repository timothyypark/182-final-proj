import torch

from .groups import parameter_groups
from .singh_groups import singh_parameter_groups


class OptimizerBundle:
    def __init__(self, treatment, control, manifest):
        self.optimizers = [treatment, control]
        self.manifest = manifest

    def zero_grad(self, set_to_none=True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()

    def state_dict(self):
        return [optimizer.state_dict() for optimizer in self.optimizers]

    def load_state_dict(self, states):
        if len(states) != len(self.optimizers):
            raise ValueError("Optimizer state count mismatch")
        for optimizer, state in zip(self.optimizers, states):
            optimizer.load_state_dict(state)


def build_optimizers(model, config):
    treatment, control, manifest = parameter_groups(model)
    name = config["name"]
    common = dict(lr=config["lr"], weight_decay=config["weight_decay"])
    if name == "adamw":
        selected = torch.optim.AdamW(treatment, **common, betas=tuple(config["betas"]), eps=config["eps"])
    elif name == "sgd_momentum":
        selected = torch.optim.SGD(
            treatment, **common, momentum=config["momentum"], nesterov=config["nesterov"]
        )
    elif name == "muon":
        selected = torch.optim.Muon(
            treatment,
            **common,
            momentum=config["momentum"],
            nesterov=config["nesterov"],
            ns_steps=config["ns_steps"],
            adjust_lr_fn=config["adjust_lr_fn"],
        )
    else:
        raise ValueError("Unknown optimizer: " + name)
    control_config = config["control"]
    shared = torch.optim.AdamW(
        control,
        lr=control_config["lr"],
        betas=tuple(control_config["betas"]),
        eps=control_config["eps"],
        weight_decay=control_config["weight_decay"],
    )
    return OptimizerBundle(selected, shared, manifest)


def _build_treatment(treatment, config):
    name = config["name"]
    common = dict(lr=config["lr"], weight_decay=config["weight_decay"])
    if name == "adamw":
        return torch.optim.AdamW(treatment, **common, betas=tuple(config["betas"]), eps=config["eps"])
    elif name == "sgd_momentum":
        return torch.optim.SGD(
            treatment, **common, momentum=config["momentum"], nesterov=config["nesterov"]
        )
    elif name == "muon":
        return torch.optim.Muon(
            treatment,
            **common,
            momentum=config["momentum"],
            nesterov=config["nesterov"],
            ns_steps=config["ns_steps"],
            adjust_lr_fn=config["adjust_lr_fn"],
        )
    raise ValueError("Unknown optimizer: " + name)


def build_singh_optimizers(model, config):
    treatment, control, manifest = singh_parameter_groups(model)
    selected = _build_treatment(treatment, config)
    control_config = config["control"]
    shared = torch.optim.AdamW(
        control,
        lr=control_config["lr"],
        betas=tuple(control_config["betas"]),
        eps=control_config["eps"],
        weight_decay=control_config["weight_decay"],
    )
    return OptimizerBundle(selected, shared, manifest)
