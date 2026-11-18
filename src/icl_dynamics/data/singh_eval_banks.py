"""Singh-style evaluation bank construction for 2-pair sequences.

Each record has 3 class_ids [ctx1, ctx2, query], 2 context_labels, a target,
optional candidate_labels (2,) and optional memorized_target.

Evaluators:
  icl_singh: train classes, bursty, labels replaced by random perm of {0,1}
  icl_heldout: val/test classes, bursty, labels replaced by random perm of {0,1}
  iwl: train classes, both context classes differ from query, true labels
  ciwl: as iwl, but one context pair carries the query's true label
  flip: train classes, bursty, context labels swapped
"""

import json
from pathlib import Path

import numpy as np

from icl_dynamics.config import digest
from .omniglot import atomic_json
from .episodes import rng_for


def _choose_distinct_bases_2(pool_bases, base_to_variants, rng, T):
    b1, b2 = rng.choice(pool_bases, 2, replace=False)
    v1 = int(rng.choice(base_to_variants[int(b1)]))
    v2 = int(rng.choice(base_to_variants[int(b2)]))
    return v1, v2


def _choose_3_distinct_bases(pool_bases, base_to_variants, rng, T):
    chosen = rng.choice(pool_bases, 3, replace=False)
    return tuple(int(rng.choice(base_to_variants[int(b)])) for b in chosen)


def _make_record(class_ids, exemplar_ids, context_labels, target, candidates=None, memorized=None):
    return {
        "class_ids": list(map(int, class_ids)),
        "exemplar_ids": list(map(int, exemplar_ids)),
        "context_labels": list(map(int, context_labels)),
        "target": int(target),
        "candidate_labels": list(map(int, candidates)) if candidates is not None else None,
        "memorized_target": int(memorized) if memorized is not None else None,
    }


def _sample_icl(data, rng, split="train"):
    T = data.T
    if T > 1:
        bases = data._base_arrays[split]
        b2v = data._base_to_variants[split]
    else:
        pool = np.array(data.classes[split])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    a, b = _choose_distinct_bases_2(bases, b2v, rng, T)
    perm = rng.permutation(2).tolist()
    mapping = {a: perm[0], b: perm[1]}

    order = [a, b]
    rng.shuffle(order)
    ctx1, ctx2 = order
    query = int(rng.choice([a, b]))

    e_ctx1 = int(rng.integers(0, 20))
    e_ctx2 = int(rng.integers(0, 20))
    e_query = int(rng.integers(0, 20))

    return _make_record(
        [ctx1, ctx2, query],
        [e_ctx1, e_ctx2, e_query],
        [mapping[ctx1], mapping[ctx2]],
        mapping[query],
        candidates=sorted(perm),
        memorized=data.labels.get(query),
    )


def _sample_iwl(data, rng):
    T = data.T
    if T > 1:
        bases = data._base_arrays["train"]
        b2v = data._base_to_variants["train"]
    else:
        pool = np.array(data.classes["train"])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    q, c1, c2 = _choose_3_distinct_bases(bases, b2v, rng, T)

    order = [c1, c2]
    rng.shuffle(order)

    e = [int(rng.integers(0, 20)) for _ in range(3)]

    return _make_record(
        [order[0], order[1], q],
        e,
        [data.labels[order[0]], data.labels[order[1]]],
        data.labels[q],
    )


def _sample_ciwl(data, rng):
    """CIWL: both context classes differ from query (like IWL), but one randomly
    chosen context slot has its label replaced with the query's true label."""
    T = data.T
    if T > 1:
        bases = data._base_arrays["train"]
        b2v = data._base_to_variants["train"]
    else:
        pool = np.array(data.classes["train"])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    q, c1, c2 = _choose_3_distinct_bases(bases, b2v, rng, T)

    ctx_classes = [c1, c2]
    rng.shuffle(ctx_classes)

    e = [int(rng.integers(0, 20)) for _ in range(3)]

    ctx_labels = [data.labels[ctx_classes[0]], data.labels[ctx_classes[1]]]
    carry_idx = int(rng.integers(0, 2))
    ctx_labels[carry_idx] = data.labels[q]

    return _make_record(
        [ctx_classes[0], ctx_classes[1], q],
        e,
        ctx_labels,
        data.labels[q],
        candidates=sorted(set(ctx_labels)),
    )


def _sample_flip(data, rng):
    T = data.T
    if T > 1:
        bases = data._base_arrays["train"]
        b2v = data._base_to_variants["train"]
    else:
        pool = np.array(data.classes["train"])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    a, b = _choose_distinct_bases_2(bases, b2v, rng, T)

    order = [a, b]
    rng.shuffle(order)
    ctx1, ctx2 = order
    query = int(rng.choice([a, b]))

    e = [int(rng.integers(0, 20)) for _ in range(3)]

    flipped = {a: data.labels[b], b: data.labels[a]}

    return _make_record(
        [ctx1, ctx2, query],
        e,
        [flipped[ctx1], flipped[ctx2]],
        flipped[query],
        candidates=sorted([data.labels[a], data.labels[b]]),
        memorized=data.labels[query],
    )


def _drawer_exemplar_pool(data, vcid, drawer_split):
    T = data.T
    base = vcid // T if T > 1 else vcid
    return data.drawer_exemplars[drawer_split][base]


def _sample_drawer_icl_heldout(data, rng, split):
    T = data.T
    if T > 1:
        bases = data._base_arrays[split]
        b2v = data._base_to_variants[split]
    else:
        pool = np.array(data.classes[split])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    a, b = _choose_distinct_bases_2(bases, b2v, rng, T)
    perm = rng.permutation(2).tolist()
    mapping = {a: perm[0], b: perm[1]}

    order = [a, b]
    rng.shuffle(order)
    ctx1, ctx2 = order
    query = int(rng.choice([a, b]))

    e_query = int(rng.integers(0, 20))
    e_ctx1 = _draw_exemplar_distinct(rng, 20, e_query) if ctx1 == query else int(rng.integers(0, 20))
    e_ctx2 = _draw_exemplar_distinct(rng, 20, e_query) if ctx2 == query else int(rng.integers(0, 20))

    return _make_record(
        [ctx1, ctx2, query],
        [e_ctx1, e_ctx2, e_query],
        [mapping[ctx1], mapping[ctx2]],
        mapping[query],
        candidates=sorted(perm),
        memorized=data.labels.get(query),
    )


def _draw_exemplar_distinct(rng, pool_size, exclude):
    e = int(rng.integers(0, pool_size - 1))
    return e + 1 if e >= exclude else e


def _draw_from_pool_distinct(rng, pool, exclude):
    alternatives = [e for e in pool if e != exclude]
    return int(rng.choice(alternatives))


def _sample_drawer_icl_known(data, rng):
    T = data.T
    if T > 1:
        bases = data._base_arrays["train"]
        b2v = data._base_to_variants["train"]
    else:
        pool = np.array(data.classes["train"])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    a, b = _choose_distinct_bases_2(bases, b2v, rng, T)
    perm = rng.permutation(2).tolist()
    mapping = {a: perm[0], b: perm[1]}

    order = [a, b]
    rng.shuffle(order)
    ctx1, ctx2 = order
    query = int(rng.choice([a, b]))

    pool_q = _drawer_exemplar_pool(data, query, "val")
    e_query = int(rng.choice(pool_q))

    if ctx1 == query:
        e_ctx1 = _draw_from_pool_distinct(rng, pool_q, e_query)
    else:
        e_ctx1 = int(rng.choice(_drawer_exemplar_pool(data, ctx1, "val")))
    if ctx2 == query:
        e_ctx2 = _draw_from_pool_distinct(rng, pool_q, e_query)
    else:
        e_ctx2 = int(rng.choice(_drawer_exemplar_pool(data, ctx2, "val")))

    return _make_record(
        [ctx1, ctx2, query],
        [e_ctx1, e_ctx2, e_query],
        [mapping[ctx1], mapping[ctx2]],
        mapping[query],
        candidates=sorted(perm),
        memorized=data.labels.get(query),
    )


def _sample_drawer_iwl(data, rng, drawer_split):
    T = data.T
    if T > 1:
        bases = data._base_arrays["train"]
        b2v = data._base_to_variants["train"]
    else:
        pool = np.array(data.classes["train"])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    q, c1, c2 = _choose_3_distinct_bases(bases, b2v, rng, T)
    order = [c1, c2]
    rng.shuffle(order)

    e = [
        int(rng.choice(_drawer_exemplar_pool(data, order[0], drawer_split))),
        int(rng.choice(_drawer_exemplar_pool(data, order[1], drawer_split))),
        int(rng.choice(_drawer_exemplar_pool(data, q, drawer_split))),
    ]

    return _make_record(
        [order[0], order[1], q],
        e,
        [data.labels[order[0]], data.labels[order[1]]],
        data.labels[q],
    )


def _sample_drawer_ciwl(data, rng, drawer_split):
    T = data.T
    if T > 1:
        bases = data._base_arrays["train"]
        b2v = data._base_to_variants["train"]
    else:
        pool = np.array(data.classes["train"])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    q, c1, c2 = _choose_3_distinct_bases(bases, b2v, rng, T)
    ctx_classes = [c1, c2]
    rng.shuffle(ctx_classes)

    e = [
        int(rng.choice(_drawer_exemplar_pool(data, ctx_classes[0], drawer_split))),
        int(rng.choice(_drawer_exemplar_pool(data, ctx_classes[1], drawer_split))),
        int(rng.choice(_drawer_exemplar_pool(data, q, drawer_split))),
    ]

    ctx_labels = [data.labels[ctx_classes[0]], data.labels[ctx_classes[1]]]
    carry_idx = int(rng.integers(0, 2))
    ctx_labels[carry_idx] = data.labels[q]

    return _make_record(
        [ctx_classes[0], ctx_classes[1], q],
        e,
        ctx_labels,
        data.labels[q],
        candidates=sorted(set(ctx_labels)),
    )


def _sample_drawer_flip(data, rng, drawer_split):
    T = data.T
    if T > 1:
        bases = data._base_arrays["train"]
        b2v = data._base_to_variants["train"]
    else:
        pool = np.array(data.classes["train"])
        bases = pool
        b2v = {int(c): np.array([c]) for c in pool}

    a, b = _choose_distinct_bases_2(bases, b2v, rng, T)
    order = [a, b]
    rng.shuffle(order)
    ctx1, ctx2 = order
    query = int(rng.choice([a, b]))

    e = [
        int(rng.choice(_drawer_exemplar_pool(data, ctx1, drawer_split))),
        int(rng.choice(_drawer_exemplar_pool(data, ctx2, drawer_split))),
        int(rng.choice(_drawer_exemplar_pool(data, query, drawer_split))),
    ]

    flipped = {a: data.labels[b], b: data.labels[a]}

    return _make_record(
        [ctx1, ctx2, query],
        e,
        [flipped[ctx1], flipped[ctx2]],
        flipped[query],
        candidates=sorted([data.labels[a], data.labels[b]]),
        memorized=data.labels[query],
    )


def singh_bank_path(data, split, seed, count):
    return data.path / "singh_banks" / f"{split}_{seed}_{count}.json"


def make_singh_bank(data, split, seed, count):
    if getattr(data, "has_drawer_split", False) and split == "drawer":
        modes = {
            "icl_heldout": lambda rng: _sample_drawer_icl_heldout(data, rng, "icl_heldout"),
            "icl_known": lambda rng: _sample_drawer_icl_known(data, rng),
            "iwl_train": lambda rng: _sample_drawer_iwl(data, rng, "train"),
            "iwl_val": lambda rng: _sample_drawer_iwl(data, rng, "val"),
            "ciwl_val": lambda rng: _sample_drawer_ciwl(data, rng, "val"),
            "flip_val": lambda rng: _sample_drawer_flip(data, rng, "val"),
        }
    else:
        modes = {
            "icl_singh": lambda rng: _sample_icl(data, rng, "train"),
            "iwl": lambda rng: _sample_iwl(data, rng),
            "ciwl": lambda rng: _sample_ciwl(data, rng),
            "flip": lambda rng: _sample_flip(data, rng),
        }
        if data.classes.get(split):
            modes["icl_heldout"] = lambda rng: _sample_icl(data, rng, split)

    banks = {}
    for mode_index, (mode, sampler) in enumerate(sorted(modes.items())):
        records = []
        for i in range(count):
            rng = rng_for(seed, mode_index, i)
            records.append(sampler(rng))
        banks[mode] = records

    body = {
        "schema": 2,
        "evaluator_style": "singh",
        "split": split,
        "seed": seed,
        "count": count,
        "split_hash": data.split_hash,
        "banks": banks,
    }
    path = singh_bank_path(data, split, seed, count)
    if path.exists() and json.loads(path.read_text()) != body:
        raise ValueError("Refusing to overwrite an incompatible immutable Singh bank")
    atomic_json(path, body)
    return path


def load_singh_bank(path, data):
    bank = json.loads(Path(path).read_text())
    if bank["split_hash"] != data.split_hash:
        raise ValueError("Singh evaluation bank belongs to a different dataset split")
    return bank, digest(bank)
