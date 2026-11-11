import math

import torch


def build_schedulers(bundle, config):
    warmup = config["warmup_steps"]

    def multiplier(index):
        step = index + 1  # LR for the next optimizer update, including update 1.
        if warmup and step <= warmup:
            return step / warmup
        if config["schedule"] == "constant":
            return 1.0
        return math.sqrt(max(1, warmup) / step)

    return [torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier) for optimizer in bundle.optimizers]
