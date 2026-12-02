"""Omniglot loading and on-GPU episode sampling.

Sequence layout follows Chan et al. (2022) / Singh et al. (2023): 8 labelled
context images followed by one query image. All sampling is vectorised on the
GPU so the data pipeline is never the bottleneck.

Class split (by character class, seeded, independent of the training seed):
  - IWL classes: fixed labels 0..n_iwl-1, used for training
  - ICL classes: held out, never seen in training, used for few-shot eval
"""
import os

import numpy as np
import torch

IMAGE_SIZE = 105
N_EXEMPLARS = 20
CONTEXT_LEN = 8


def build_cache(root, cache_path):
    """Read both torchvision Omniglot splits into one uint8 array [1623, 20, 105, 105]."""
    import torchvision

    per_class = {}
    offset = 0
    for background in (True, False):
        ds = torchvision.datasets.Omniglot(root, background=background, download=True)
        for i in range(len(ds)):
            img, target = ds[i]
            arr = 255 - np.asarray(img.convert("L"), dtype=np.uint8)  # strokes = 255
            per_class.setdefault(offset + target, []).append(arr)
        offset += len(ds._characters)
    classes = sorted(per_class)
    assert all(len(per_class[c]) == N_EXEMPLARS for c in classes)
    images = np.stack([np.stack(per_class[c]) for c in classes])
    np.save(cache_path, images)
    return images


def load_omniglot(root="data"):
    cache_path = os.path.join(root, "omniglot_all_uint8.npy")
    if os.path.exists(cache_path):
        return np.load(cache_path)
    return build_cache(root, cache_path)


def augment_classes(images):
    """8x the classes with flips and 90-degree rotations (Chan et al. 2022).

    New class index = base_class * 8 + transform, so the 8 variants of one base
    character are contiguous and can be kept on the same side of the split.
    """
    out = []
    for flip in (False, True):
        for rot in range(4):
            x = images.flip(-1) if flip else images
            out.append(torch.rot90(x, rot, dims=(-2, -1)))
    return torch.stack(out, dim=1).reshape(-1, *images.shape[1:])


class EpisodeSampler:
    def __init__(self, device, root="data", icl_frac=0.25, split_seed=0,
                 augment=False, min_labels=1600):
        images = torch.from_numpy(load_omniglot(root)).to(device)
        n_base = images.shape[0]
        perm = np.random.default_rng(split_seed).permutation(n_base)
        n_icl_base = int(round(icl_frac * n_base))
        iwl_base, icl_base = perm[: n_base - n_icl_base], perm[n_base - n_icl_base:]
        if augment:
            images = augment_classes(images)
            expand = lambda b: (b[:, None] * 8 + np.arange(8)[None]).reshape(-1)
            iwl_base, icl_base = expand(iwl_base), expand(icl_base)
        self.images = images  # uint8 [C, 20, H, W]
        self.device = device
        # iwl_classes[label] = image-class index; the label of an IWL class is
        # its position in this tensor and never changes.
        self.iwl_classes = torch.as_tensor(iwl_base, device=device)
        self.icl_classes = torch.as_tensor(icl_base, device=device)
        self.n_iwl = len(iwl_base)
        self.n_icl = len(icl_base)
        self.n_labels = max(min_labels, self.n_iwl)

    # ---- helpers -----------------------------------------------------------
    def _distinct(self, b, n, k, g):
        """k distinct integers in [0, n) for each of b rows."""
        return torch.rand(b, n, device=self.device, generator=g).topk(k, dim=1).indices

    def _images(self, classes, g):
        """classes: [B, S] image-class indices -> float images [B, S, 1, H, W]."""
        ex = torch.randint(0, N_EXEMPLARS, classes.shape, device=self.device, generator=g)
        return self.images[classes, ex].unsqueeze(2).float().div_(255.0)

    def _shuffle_context(self, g, *tensors):
        b = tensors[0].shape[0]
        order = torch.rand(b, CONTEXT_LEN, device=self.device, generator=g).argsort(dim=1)
        return [t.gather(1, order) for t in tensors]

    # ---- training sequences ------------------------------------------------
    def bursty(self, b, g):
        """3x query class, 3x distractor class, 2 other classes; fixed labels."""
        c = self._distinct(b, self.n_iwl, 4, g)  # query, distractor, other, other
        ctx = c[:, [0, 0, 0, 1, 1, 1, 2, 3]]
        (ctx,) = self._shuffle_context(g, ctx)
        labels = torch.cat([ctx, c[:, :1]], dim=1)
        return self._images(self.iwl_classes[labels], g), labels

    def non_bursty(self, b, g):
        """9 iid uniform classes with fixed labels; context is uninformative
        except for rare chance repeats."""
        labels = torch.randint(0, self.n_iwl, (b, CONTEXT_LEN + 1), device=self.device, generator=g)
        return self._images(self.iwl_classes[labels], g), labels

    def train_batch(self, b, p_bursty, g):
        nb = int((torch.rand(b, device=self.device, generator=g) < p_bursty).sum().item())
        parts = []
        if nb > 0:
            parts.append(self.bursty(nb, g))
        if b - nb > 0:
            parts.append(self.non_bursty(b - nb, g))
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    # ---- evaluation sequences ----------------------------------------------
    def eval_iwl(self, b, g):
        """Trained classes, fixed labels, query class absent from the context.
        Only memorised image->label knowledge can solve this."""
        labels = self._distinct(b, self.n_iwl, CONTEXT_LEN + 1, g)
        return self._images(self.iwl_classes[labels], g), labels, {}

    def _two_way(self, b, n, g):
        c = self._distinct(b, n, 2, g)  # [B, 2] class slots
        slot = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=self.device).expand(b, -1)
        (slot,) = self._shuffle_context(g, slot)
        qslot = torch.randint(0, 2, (b, 1), device=self.device, generator=g)
        slot = torch.cat([slot, qslot], dim=1)  # [B, 9]
        return c, slot

    def eval_icl(self, b, g, label_mode="random"):
        """Held-out classes, 2-way 4-shot, labels reassigned per sequence.
        Only the context can solve this.

        label_mode 'random': two distinct random labels from the trained range.
        label_mode '01': labels 0 and 1 (Chan et al. / Singh et al. convention).
        """
        c, slot = self._two_way(b, self.n_icl, g)
        if label_mode == "01":
            pair = torch.rand(b, 2, device=self.device, generator=g).argsort(dim=1)
        else:
            pair = self._distinct(b, self.n_iwl, 2, g)
        labels = pair.gather(1, slot)
        classes = self.icl_classes[c.gather(1, slot)]
        return self._images(classes, g), labels, {"pair": pair}

    def eval_override(self, b, g):
        """Trained classes A and B, 2-way 4-shot, but with their labels swapped
        in the context. Target = the context (swapped) label; `memorized` = the
        label stored in the weights. Measures which strategy wins a conflict."""
        c, slot = self._two_way(b, self.n_iwl, g)  # c holds true labels
        swapped = c.flip(1)
        labels = swapped.gather(1, slot)
        true = c.gather(1, slot)
        return self._images(self.iwl_classes[true], g), labels, {"pair": c, "memorized": true[:, -1]}
