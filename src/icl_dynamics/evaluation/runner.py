import torch

from icl_dynamics.data.episodes import materialize
from .metrics import batch_metrics


@torch.inference_mode()
def evaluate(model, data, bank, batch_size=32, device="cpu"):
    was_training = model.training
    model.eval()
    results = {}
    try:
        for mode, records in bank["banks"].items():
            totals = {}
            for start in range(0, len(records), batch_size):
                batch = materialize(data, records[start : start + batch_size], device)
                logits = model(batch.images, batch.context_labels, no_context=mode.startswith("no_context"))
                for name, value in batch_metrics(
                    logits, batch.targets, batch.candidate_labels, batch.memorized_targets
                ).items():
                    totals[name] = totals.get(name, 0.0) + value
            results[mode] = {key: value / len(records) for key, value in totals.items()}
            results[mode]["episodes"] = len(records)
    finally:
        model.train(was_training)
    return results
