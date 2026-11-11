from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class EpisodeBatch:
    images: torch.Tensor
    context_labels: torch.Tensor
    targets: torch.Tensor
    class_ids: torch.Tensor
    exemplar_ids: torch.Tensor
    candidate_labels: torch.Tensor | None = None
    memorized_targets: torch.Tensor | None = None


def rng_for(seed, step, element):
    return np.random.default_rng(np.random.SeedSequence([seed, step, element]))


def record(classes, labels, target, rng, candidates=None, memorized=None):
    # Sampling without replacement within each class also excludes the query exemplar.
    exemplars = np.empty(9, dtype=np.int64)
    for cid in set(classes):
        positions = np.flatnonzero(np.asarray(classes) == cid)
        exemplars[positions] = rng.choice(20, size=len(positions), replace=False)
    return dict(
        class_ids=list(map(int, classes)),
        exemplar_ids=exemplars.tolist(),
        context_labels=list(map(int, labels)),
        target=int(target),
        candidate_labels=candidates,
        memorized_target=memorized,
    )


def sample_bursty_episode(data, rng):
    query, distractor, other1, other2 = rng.choice(data.classes["train"], 4, replace=False).tolist()
    support = [query] * 3 + [distractor] * 3 + [other1, other2]
    rng.shuffle(support)
    return record(support + [query], [data.labels[c] for c in support], data.labels[query], rng)


def sample_nonbursty_episode(data, rng):
    classes = rng.choice(data.classes["train"], 9, replace=True).tolist()
    return record(classes, [data.labels[c] for c in classes[:8]], data.labels[classes[-1]], rng)


def sample_no_support_episode(data, rng):
    query = int(rng.choice(data.classes["train"]))
    others = [c for c in data.classes["train"] if c != query]
    support = rng.choice(others, 8, replace=True).tolist()
    return record(support + [query], [data.labels[c] for c in support], data.labels[query], rng)


def sample_icl_episode(data, rng, split="val", override=False):
    if len(data.classes[split]) < 2:
        raise ValueError(f"No held-out {split} classes in this split; do not use test for tuning")
    a, b = rng.choice(data.classes[split], 2, replace=False).tolist()
    candidates = [data.labels[b], data.labels[a]] if override else rng.permutation(2).tolist()
    mapping = {a: candidates[0], b: candidates[1]}
    support = [a] * 4 + [b] * 4
    rng.shuffle(support)
    query = int(rng.choice([a, b]))
    return record(
        support + [query],
        [mapping[c] for c in support],
        mapping[query],
        rng,
        sorted(candidates),
        data.labels.get(query),
    )


def sample_context_override_episode(data, rng):
    return sample_icl_episode(data, rng, split="train", override=True)


def materialize(data, records, device="cpu"):
    classes = np.array([r["class_ids"] for r in records])
    exemplars = np.array([r["exemplar_ids"] for r in records])
    images = (
        torch.from_numpy(data.images[classes, exemplars].copy()).unsqueeze(2).to(device, torch.float32) / 255
    )

    def tensor(key):
        values = [r[key] for r in records]
        return None if values[0] is None else torch.tensor(values, dtype=torch.long, device=device)

    return EpisodeBatch(
        images,
        tensor("context_labels"),
        tensor("target"),
        tensor("class_ids"),
        tensor("exemplar_ids"),
        tensor("candidate_labels"),
        tensor("memorized_target"),
    )


def training_records(data, seed, step, batch_size, p_bursty, offset=0, nonbursty="iid"):
    if nonbursty not in ("iid", "no_support"):
        raise ValueError("nonbursty must be iid or no_support")
    result = []
    for element in range(offset, offset + batch_size):
        rng = rng_for(seed, step, element)
        sampler = (
            sample_bursty_episode
            if rng.random() < p_bursty
            else (sample_nonbursty_episode if nonbursty == "iid" else sample_no_support_episode)
        )
        result.append(sampler(data, rng))
    return result
