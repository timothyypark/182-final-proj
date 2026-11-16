"""Precompute frozen ResNet18 ImageNet features for all Omniglot images (augmented)."""

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .omniglot import atomic_json, file_hash


WEIGHTS_NAME = "ResNet18_Weights.IMAGENET1K_V1"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _apply_transform_np(img_2d, t):
    k = t % 4
    result = np.rot90(img_2d, k)
    if t // 4 == 1:
        result = np.fliplr(result)
    return result


def _build_encoder(weights_name):
    if weights_name is None:
        return None
    import torchvision
    weights = torchvision.models.get_weight(weights_name)
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _preprocess_batch(images_uint8, device):
    """images_uint8: (B, 105, 105) uint8 numpy array.

    Omniglot PNGs have dark strokes on a white background (raw PNG convention,
    no inversion). Our images.npy stores these raw values. We replicate
    grayscale to 3 channels, resize to 224 via bilinear interpolation, and
    normalize with ImageNet stats. No center-crop is applied since input is
    already square and resize targets the full 224x224.
    """
    x = torch.from_numpy(images_uint8.copy()).float().div(255.0)
    x = x.unsqueeze(1).expand(-1, 3, -1, -1)
    x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    x = x.to(device)
    x = (x - mean) / std
    return x


def extract_features(
    images_npy_path,
    output_dir,
    n_transforms=8,
    device="cpu",
    batch_size=256,
    limit=None,
    weights_name=WEIGHTS_NAME,
):
    """Extract 512-d features for all 1623 x T x 20 images.

    Args:
        images_npy_path: path to images.npy (1623, 20, 105, 105) uint8
        output_dir: directory to write features.npy and features_meta.json
        n_transforms: number of augmentation transforms (8 for rot x flip)
        device: torch device
        batch_size: images per forward pass
        limit: if set, only process this many base classes (for testing)
        weights_name: torchvision weight name, or None for random init
    """
    images = np.load(images_npy_path, mmap_mode="r")
    n_classes = images.shape[0]
    if limit is not None:
        n_classes = min(n_classes, limit)
    n_exemplars = images.shape[1]
    total = n_classes * n_transforms * n_exemplars

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feat_path = output_dir / "features.npy"
    meta_path = output_dir / "features_meta.json"

    model = _build_encoder(weights_name)
    if model is not None:
        model = model.to(device)

    feat_tmp = output_dir / "features.tmp.npy"
    features = np.lib.format.open_memmap(
        feat_tmp, mode="w+", dtype=np.float32, shape=(n_classes, n_transforms, n_exemplars, 512)
    )

    processed = 0
    buf_imgs = []
    buf_locs = []

    def flush():
        nonlocal processed, buf_imgs, buf_locs
        if not buf_imgs:
            return
        batch_np = np.stack(buf_imgs)
        with torch.no_grad():
            preprocessed = _preprocess_batch(batch_np, device)
            if model is not None:
                out = model(preprocessed)
            else:
                out = torch.randn(preprocessed.shape[0], 512, device=device)
            out_np = out.cpu().numpy()
        for i, (c, t, e) in enumerate(buf_locs):
            features[c, t, e] = out_np[i]  # noqa: F821
        processed += len(buf_imgs)
        buf_imgs = []
        buf_locs = []

    for c in range(n_classes):
        for t in range(n_transforms):
            for e in range(n_exemplars):
                raw = np.array(images[c, e])
                aug = _apply_transform_np(raw, t)
                buf_imgs.append(aug)
                buf_locs.append((c, t, e))
                if len(buf_imgs) >= batch_size:
                    flush()
                    if processed % (batch_size * 100) == 0:
                        print(f"  features: {processed}/{total}", flush=True)

    flush()
    features.flush()
    del features
    os.replace(feat_tmp, feat_path)

    images_hash = file_hash(images_npy_path)
    features_hash = file_hash(feat_path)

    augment_config = {
        "rotations": [0, 1, 2, 3],
        "flip": True,
        "n_transforms": n_transforms,
        "transform_spec": "rot k*90 CCW then optional LR flip; vcid = base*8 + t",
    }

    meta = {
        "weights": weights_name,
        "preprocessing": "Resize(224) bilinear -> grayscale replicated to 3ch -> /255 -> ImageNet normalize (no center-crop, input is square)",
        "image_polarity": "dark strokes on white background (raw Omniglot PNG convention, no inversion)",
        "augmentation": augment_config,
        "images_npy_sha256": images_hash,
        "features_sha256": features_hash,
        "shape": [n_classes, n_transforms, n_exemplars, 512],
        "dtype": "float32",
    }
    atomic_json(meta_path, meta)
    print(f"Features saved: {feat_path} ({features_hash[:16]}...)")
    return feat_path, meta
