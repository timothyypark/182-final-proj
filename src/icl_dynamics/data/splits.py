import numpy as np


def make_split(counts, seed):
    if len(counts) != 3 or sum(counts) != 1623 or any(n < 0 for n in counts):
        raise ValueError("Expected train/val/test counts totaling 1623")
    permutation = np.random.default_rng(seed).permutation(1623)
    assignment, labels = {}, {}
    start = 0
    for split, count in zip(("train", "val", "test"), counts):
        ids = sorted(permutation[start : start + count].tolist())
        assignment.update({cid: split for cid in ids})
        if split == "train":
            labels = {cid: label for label, cid in enumerate(ids)}
        start += count
    return assignment, labels


def make_drawer_alpha_split(index_records, drawer_seed, drawer_counts=(14, 6)):
    if len(drawer_counts) != 2 or sum(drawer_counts) != 20 or any(n < 0 for n in drawer_counts):
        raise ValueError("drawer_counts must be 2 non-negative ints summing to 20")

    char_records = index_records[::20]
    train_cids = []
    heldout_cids = []
    heldout_alphabets = set()
    for rec in char_records:
        cid = rec["global_class_id"]
        if rec["source_archive"] == "images_background":
            train_cids.append(cid)
        else:
            heldout_cids.append(cid)
            heldout_alphabets.add(rec["alphabet"])

    assignment = {}
    for cid in train_cids:
        assignment[cid] = "train"
    for cid in heldout_cids:
        assignment[cid] = "icl_heldout"

    labels = {cid: label for label, cid in enumerate(sorted(train_cids))}

    drawer_rng = np.random.default_rng(drawer_seed)
    drawer_splits = {}
    for cid in sorted(train_cids):
        p = drawer_rng.permutation(20).tolist()
        t, v = drawer_counts
        drawer_splits[cid] = {
            "train": sorted(p[:t]),
            "val": sorted(p[t:t + v]),
        }

    return assignment, labels, drawer_splits, sorted(heldout_alphabets)
