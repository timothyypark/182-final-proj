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


def _choose_distinct(pool, n, rng, T, replace=False, *, bases=None, base_to_variants=None):
    if T == 1:
        return rng.choice(pool, n, replace=replace).tolist()
    if bases is None:
        pool = np.asarray(pool)
        bases = np.unique(pool // T)
        base_to_variants = {int(b): pool[pool // T == b] for b in bases}
    chosen_bases = rng.choice(bases, n, replace=replace)
    result = []
    for b in chosen_bases:
        result.append(int(rng.choice(base_to_variants[int(b)])))
    return result


def _choose_with_replacement_distinct_base(pool, n, rng, T, *, bases=None, base_to_variants=None):
    if T == 1:
        return rng.choice(pool, n, replace=True).tolist()
    if bases is None:
        pool = np.asarray(pool)
        bases = np.unique(pool // T)
        base_to_variants = {int(b): pool[pool // T == b] for b in bases}
    chosen_bases = rng.choice(bases, n, replace=True).tolist()
    # A repeated base reuses its first-drawn transform, so an episode never mixes two
    # transforms of one base character; each position stays uniform over virtual classes.
    picked = {}
    for b in chosen_bases:
        if b not in picked:
            picked[b] = int(rng.choice(base_to_variants[int(b)]))
    return [picked[b] for b in chosen_bases]


def _split_precomputed(data, split):
    if data.T > 1:
        return dict(bases=data._base_arrays[split], base_to_variants=data._base_to_variants[split])
    return {}


def sample_bursty_episode(data, rng):
    pc = _split_precomputed(data, "train")
    chosen = _choose_distinct(data.classes["train"], 4, rng, data.T, replace=False, **pc)
    query, distractor, other1, other2 = chosen
    support = [query] * 3 + [distractor] * 3 + [other1, other2]
    rng.shuffle(support)
    return record(support + [query], [data.labels[c] for c in support], data.labels[query], rng)


def sample_nonbursty_episode(data, rng):
    pc = _split_precomputed(data, "train")
    classes = _choose_with_replacement_distinct_base(data.classes["train"], 9, rng, data.T, **pc)
    return record(classes, [data.labels[c] for c in classes[:8]], data.labels[classes[-1]], rng)


def sample_no_support_episode(data, rng):
    pc = _split_precomputed(data, "train")
    query = _choose_distinct(data.classes["train"], 1, rng, data.T, **pc)[0]
    T = data.T
    if T == 1:
        others = [c for c in data.classes["train"] if c != query]
        support = _choose_with_replacement_distinct_base(others, 8, rng, T)
    else:
        query_base = query // T
        bases = data._base_arrays["train"]
        other_bases = bases[bases != query_base]
        other_b2v = {int(b): data._base_to_variants["train"][int(b)] for b in other_bases}
        support = _choose_with_replacement_distinct_base(
            None, 8, rng, T, bases=other_bases, base_to_variants=other_b2v
        )
    return record(support + [query], [data.labels[c] for c in support], data.labels[query], rng)


def sample_icl_episode(data, rng, split="val", override=False):
    T = data.T
    n_base = len(data._base_arrays[split]) if T > 1 else len(data.classes[split])
    if n_base < 2:
        raise ValueError(
            f"Need at least 2 distinct base characters in the {split!r} split for ICL episodes; got {n_base}"
        )
    pc = _split_precomputed(data, split)
    a, b = _choose_distinct(data.classes[split], 2, rng, data.T, replace=False, **pc)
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


def _apply_augment(images, transforms, T):
    aug = images.clone()
    for t in range(1, T):
        mask = transforms == t
        if not mask.any():
            continue
        k = t % 4
        flip = t // 4 == 1
        selected = images[mask]
        if k:
            selected = torch.rot90(selected, k, dims=(-2, -1))
        if flip:
            selected = selected.flip(-1)
        aug[mask] = selected
    return aug


def materialize(data, records, device="cpu"):
    classes = np.array([r["class_ids"] for r in records])
    exemplars = np.array([r["exemplar_ids"] for r in records])
    T = data.T
    if T == 1:
        base_classes = classes
        transforms = None
    else:
        base_classes = classes // T
        transforms = classes % T
    raw = torch.from_numpy(data.images[base_classes, exemplars].copy()).unsqueeze(2)
    if transforms is not None:
        transforms_t = torch.from_numpy(transforms)
        raw = _apply_augment(raw, transforms_t, T)
    images = raw.to(device, torch.float32) / 255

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
