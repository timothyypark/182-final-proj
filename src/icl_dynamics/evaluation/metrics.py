import torch


def batch_metrics(logits, targets, candidates=None, memorized=None):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite evaluation logits")
    result = {"full_accuracy": (logits.argmax(-1) == targets).float().sum().item()}
    if candidates is not None:
        restricted = candidates.gather(1, logits.gather(1, candidates).argmax(-1, keepdim=True)).squeeze(1)
        result["restricted_accuracy"] = (restricted == targets).float().sum().item()
        result["candidate_probability_mass"] = logits.softmax(-1).gather(1, candidates).sum().item()
    if memorized is not None:
        result["memorized_accuracy"] = (logits.argmax(-1) == memorized).float().sum().item()
    return result
