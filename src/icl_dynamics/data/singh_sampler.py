"""Fast GPU-resident sampler for Singh-style 2-pair sequences with precomputed features.

Sequences: [x1, l1, x2, l2, xq] = 5 tokens, 2 context pairs + query.
Bursty: one pair from query class, one distractor pair from a different base character, order shuffled.
Non-bursty: both context classes differ from query class (distinct base characters).
Exemplars drawn WITH replacement from 20 (context exemplar can equal query image).
"""

import torch
import numpy as np


class SinghSampler:
    """Vectorized batch sampler operating on a preloaded features tensor.

    features_tensor: (n_base_classes, n_transforms, 20, 512) on device
    train_vcids: sorted list of train virtual class IDs
    labels: dict vcid -> label
    T: number of transforms per base class
    train_exemplar_ids: optional dict base_cid -> list of allowed exemplar ids
    """

    def __init__(self, features_tensor, train_vcids, labels, T, device, train_exemplar_ids=None):
        self.device = device
        self.T = T
        self.n_exemplars = 20
        self.features = features_tensor

        vcids = np.array(train_vcids)
        self.train_vcids = torch.tensor(vcids, dtype=torch.long, device=device)
        self.train_labels = torch.tensor(
            [labels[int(v)] for v in vcids], dtype=torch.long, device=device
        )
        bases = np.unique(vcids // T)
        self.train_bases = torch.tensor(bases, dtype=torch.long, device=device)
        self.n_bases = len(bases)

        base_to_idx = {int(b): [] for b in bases}
        for i, v in enumerate(vcids):
            base_to_idx[int(v) // T].append(i)
        max_per_base = max(len(v) for v in base_to_idx.values())
        base_vcid_table = torch.zeros(self.n_bases, max_per_base, dtype=torch.long, device=device)
        base_count = torch.zeros(self.n_bases, dtype=torch.long, device=device)
        base_idx_map = {int(b): i for i, b in enumerate(bases)}
        for b, indices in base_to_idx.items():
            bi = base_idx_map[b]
            base_count[bi] = len(indices)
            for j, idx in enumerate(indices):
                base_vcid_table[bi, j] = idx
        self.base_vcid_table = base_vcid_table
        self.base_count = base_count
        self.base_idx_map = base_idx_map

        if train_exemplar_ids is not None:
            n_allowed = len(next(iter(train_exemplar_ids.values())))
            self.n_drawer_exemplars = n_allowed
            exemplar_table = torch.zeros(self.n_bases, n_allowed, dtype=torch.long, device=device)
            for b_int, bi in base_idx_map.items():
                eids = train_exemplar_ids[b_int]
                exemplar_table[bi] = torch.tensor(eids, dtype=torch.long, device=device)
            self.exemplar_table = exemplar_table
        else:
            self.exemplar_table = None

    def sample_batch(self, batch_size, p_bursty, gen):
        """Sample a batch of Singh-style 2-pair sequences.

        Returns:
            features: (B, 3, 512) - [ctx1_feat, ctx2_feat, query_feat]
            context_labels: (B, 2) - labels for the two context pairs
            targets: (B,) - true label of query class
        """
        is_bursty = torch.rand(batch_size, generator=gen, device=self.device) < p_bursty

        query_base_idx = torch.randint(0, self.n_bases, (batch_size,), generator=gen, device=self.device)
        # dist1 != query: draw from [0, n-1) then skip past query
        d1_raw = torch.randint(0, self.n_bases - 1, (batch_size,), generator=gen, device=self.device)
        dist1_base_idx = d1_raw + (d1_raw >= query_base_idx).long()
        # dist2 != query and != dist1: draw from [0, n-2) then skip past both
        d2_raw = torch.randint(0, self.n_bases - 2, (batch_size,), generator=gen, device=self.device)
        lo = torch.min(query_base_idx, dist1_base_idx)
        hi = torch.max(query_base_idx, dist1_base_idx)
        dist2_base_idx = d2_raw + (d2_raw >= lo).long()
        dist2_base_idx = dist2_base_idx + (dist2_base_idx >= hi).long()

        def pick_vcid_from_base(base_indices):
            counts = self.base_count[base_indices]
            within = torch.randint(0, 1000000, (batch_size,), generator=gen, device=self.device) % counts
            vcid_idx = self.base_vcid_table[base_indices, within]
            return vcid_idx

        query_vidx = pick_vcid_from_base(query_base_idx)
        dist_vidx = pick_vcid_from_base(dist1_base_idx)
        dist2_vidx = pick_vcid_from_base(dist2_base_idx)

        ctx1_vidx = torch.where(is_bursty, query_vidx, dist_vidx)
        ctx2_vidx = torch.where(is_bursty, dist_vidx, dist2_vidx)

        swap = torch.rand(batch_size, generator=gen, device=self.device) > 0.5
        final_ctx1 = torch.where(swap, ctx2_vidx, ctx1_vidx)
        final_ctx2 = torch.where(swap, ctx1_vidx, ctx2_vidx)

        query_vcids = self.train_vcids[query_vidx]
        ctx1_vcids = self.train_vcids[final_ctx1]
        ctx2_vcids = self.train_vcids[final_ctx2]

        ctx1_base = ctx1_vcids // self.T
        ctx1_t = ctx1_vcids % self.T
        ctx2_base = ctx2_vcids // self.T
        ctx2_t = ctx2_vcids % self.T
        q_base = query_vcids // self.T
        q_t = query_vcids % self.T

        if self.exemplar_table is not None:
            ctx1_base_idx_pre = torch.where(is_bursty, query_base_idx, dist1_base_idx)
            ctx2_base_idx_pre = torch.where(is_bursty, dist1_base_idx, dist2_base_idx)
            final_ctx1_base_idx = torch.where(swap, ctx2_base_idx_pre, ctx1_base_idx_pre)
            final_ctx2_base_idx = torch.where(swap, ctx1_base_idx_pre, ctx2_base_idx_pre)

            draw1 = torch.randint(0, self.n_drawer_exemplars, (batch_size,), generator=gen, device=self.device)
            draw2 = torch.randint(0, self.n_drawer_exemplars, (batch_size,), generator=gen, device=self.device)
            draw_q = torch.randint(0, self.n_drawer_exemplars, (batch_size,), generator=gen, device=self.device)

            ctx1_exemplar = self.exemplar_table[final_ctx1_base_idx, draw1]
            ctx2_exemplar = self.exemplar_table[final_ctx2_base_idx, draw2]
            q_exemplar = self.exemplar_table[query_base_idx, draw_q]
        else:
            ctx1_exemplar = torch.randint(0, self.n_exemplars, (batch_size,), generator=gen, device=self.device)
            ctx2_exemplar = torch.randint(0, self.n_exemplars, (batch_size,), generator=gen, device=self.device)
            q_exemplar = torch.randint(0, self.n_exemplars, (batch_size,), generator=gen, device=self.device)

        ctx1_feat = self.features[ctx1_base, ctx1_t, ctx1_exemplar]
        ctx2_feat = self.features[ctx2_base, ctx2_t, ctx2_exemplar]
        q_feat = self.features[q_base, q_t, q_exemplar]

        features = torch.stack([ctx1_feat, ctx2_feat, q_feat], dim=1)
        ctx1_labels = self.train_labels[final_ctx1]
        ctx2_labels = self.train_labels[final_ctx2]
        context_labels = torch.stack([ctx1_labels, ctx2_labels], dim=1)
        targets = self.train_labels[query_vidx]

        return features, context_labels, targets


class SinghEvalBank:
    """Precomputed evaluation bank for Singh-style evaluators.

    Each bank entry:
      features: (3, 512) for [ctx1, ctx2, query]
      context_labels: (2,)
      target: scalar
      candidate_labels: (2,) or None
      memorized_target: scalar or None
    """

    def __init__(self, records, features_tensor, T, device):
        self.records = records
        self.device = device
        self._precompute(features_tensor, T)

    def _precompute(self, features_tensor, T):
        n = len(self.records)
        feats = torch.zeros(n, 3, 512, device=self.device)
        ctx_labels = torch.zeros(n, 2, dtype=torch.long, device=self.device)
        targets = torch.zeros(n, dtype=torch.long, device=self.device)
        has_candidates = self.records[0].get("candidate_labels") is not None
        has_memorized = self.records[0].get("memorized_target") is not None

        if has_candidates:
            candidates = torch.zeros(n, 2, dtype=torch.long, device=self.device)
        if has_memorized:
            memorized = torch.zeros(n, dtype=torch.long, device=self.device)

        for i, rec in enumerate(self.records):
            for j in range(3):
                vcid = rec["class_ids"][j]
                eid = rec["exemplar_ids"][j]
                base = vcid // T
                t = vcid % T
                feats[i, j] = features_tensor[base, t, eid]
            ctx_labels[i, 0] = rec["context_labels"][0]
            ctx_labels[i, 1] = rec["context_labels"][1]
            targets[i] = rec["target"]
            if has_candidates:
                candidates[i, 0] = rec["candidate_labels"][0]
                candidates[i, 1] = rec["candidate_labels"][1]
            if has_memorized:
                memorized[i] = rec["memorized_target"]

        self.features = feats
        self.context_labels = ctx_labels
        self.targets = targets
        self.candidate_labels = candidates if has_candidates else None
        self.memorized_targets = memorized if has_memorized else None

    def __len__(self):
        return len(self.records)
