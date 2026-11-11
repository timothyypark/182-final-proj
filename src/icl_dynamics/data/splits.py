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
