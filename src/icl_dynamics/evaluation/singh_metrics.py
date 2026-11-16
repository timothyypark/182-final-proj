"""Singh-style evaluation: restricted and full-vocab accuracy on precomputed banks."""

import torch


@torch.inference_mode()
def evaluate_singh(model, eval_banks, batch_size=256):
    was_training = model.training
    model.eval()
    results = {}
    try:
        for mode, bank in eval_banks.items():
            n = len(bank)
            correct_full = 0
            correct_restricted = 0
            correct_memorized = 0
            total = 0
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                feats = bank.features[start:end]
                ctx_labels = bank.context_labels[start:end]
                targets = bank.targets[start:end]
                logits = model(feats, ctx_labels)
                preds_full = logits.argmax(-1)
                correct_full += (preds_full == targets).sum().item()
                if bank.candidate_labels is not None:
                    cands = bank.candidate_labels[start:end]
                    restricted_logits = logits.gather(1, cands)
                    restricted_preds = cands.gather(1, restricted_logits.argmax(-1, keepdim=True)).squeeze(1)
                    correct_restricted += (restricted_preds == targets).sum().item()
                if bank.memorized_targets is not None:
                    mem = bank.memorized_targets[start:end]
                    correct_memorized += (preds_full == mem).sum().item()
                total += end - start

            entry = {"full_accuracy": correct_full / total, "episodes": total}
            if bank.candidate_labels is not None:
                entry["restricted_accuracy"] = correct_restricted / total
            if bank.memorized_targets is not None:
                entry["memorized_accuracy"] = correct_memorized / total
            results[mode] = entry
    finally:
        model.train(was_training)
    return results
