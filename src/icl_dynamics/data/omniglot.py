"""Original PNGs, checksum-verified archives, stable class IDs and lossless uint8 storage."""

import hashlib
import io
import json
import os
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from icl_dynamics.config import digest
from .splits import make_split, make_drawer_alpha_split

ARCHIVES = {
    "images_background": "ad41ab679c8b5d90b271ef46be6987cc81211774a695c29dcc5367b2b26ee640",
    "images_evaluation": "1f61a8f3366785b057fc117d9228e78a16e3d976c8953b2a10fcc74cf0609cee",
}
SOURCE = "https://raw.githubusercontent.com/brendenlake/omniglot/master/python/"


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, path)


def _validate_augment(config):
    aug = config.get("augment")
    if not aug:
        return 1
    if aug.get("rotations") != [0, 1, 2, 3]:
        raise ValueError(f"augment.rotations must be exactly [0, 1, 2, 3]; got {aug.get('rotations')!r}")
    flip = aug.get("flip")
    if not isinstance(flip, bool):
        raise ValueError(f"augment.flip must be a bool; got {flip!r}")
    return 4 * (2 if flip else 1)


def split_path(config):
    if config.get("split_mode") == "drawer_alpha":
        key = {
            "split_mode": "drawer_alpha",
            "drawer_seed": config["drawer_seed"],
            "drawer_counts": config["drawer_counts"],
        }
    else:
        key = {"counts": config["counts"], "seed": config["split_seed"]}
    if "augment" in config:
        key["augment"] = config["augment"]
    return Path(config["root"]) / ("split_" + digest(key)[:16])


def prepare(config):
    _validate_augment(config)
    root = Path(config["root"])
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in ARCHIVES.items():
        path = raw / (name + ".zip")
        if not path.exists():
            temporary = path.with_suffix(".download")
            urllib.request.urlretrieve(SOURCE + path.name, temporary)
            if file_hash(temporary) != expected:
                temporary.unlink()
                raise ValueError("Archive checksum mismatch: " + name)
            os.replace(temporary, path)
        if file_hash(path) != expected:
            raise ValueError("Archive checksum mismatch: " + name)
    image_path = root / "images.npy"
    index_path = root / "index.json"
    if not image_path.exists() or not index_path.exists():
        classes = []
        for archive in ARCHIVES:
            with zipfile.ZipFile(raw / (archive + ".zip")) as z:
                if z.testzip() is not None:
                    raise ValueError("Corrupt zip archive")
                groups = {}
                for name in sorted(z.namelist()):
                    parts = Path(name).parts
                    if name.endswith(".png") and len(parts) == 4:
                        groups.setdefault((archive, parts[1], parts[2]), []).append(name)
                for key, names in sorted(groups.items()):
                    if len(names) != 20:
                        raise ValueError(f"Expected 20 exemplars: {key}")
                    classes.append((key, names))
        if len(classes) != 1623:
            raise ValueError("Expected 1623 classes")
        classes.sort(key=lambda item: item[0])
        temp = root / "images.tmp.npy"
        array = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8, shape=(1623, 20, 105, 105))
        index = []
        archives = {name: zipfile.ZipFile(raw / (name + ".zip")) for name in ARCHIVES}
        try:
            for cid, ((archive, alphabet, character), names) in enumerate(classes):
                for exemplar, name in enumerate(names):
                    with Image.open(io.BytesIO(archives[archive].read(name))) as im:
                        pixels = np.asarray(im.convert("L"))
                    if pixels.shape != (105, 105):
                        raise ValueError("Unexpected image dimensions")
                    array[cid, exemplar] = pixels
                    index.append(
                        dict(
                            global_class_id=cid,
                            alphabet=alphabet,
                            character_name=character,
                            source_archive=archive,
                            exemplar_id=exemplar,
                            source_image=name,
                            image_offset=cid * 20 + exemplar,
                        )
                    )
            array.flush()
            del array
            os.replace(temp, image_path)
            atomic_json(
                index_path, {"archives": ARCHIVES, "images_sha256": file_hash(image_path), "records": index}
            )
        finally:
            for archive in archives.values():
                archive.close()
    index = json.loads(index_path.read_text())
    if file_hash(image_path) != index["images_sha256"]:
        raise ValueError("Processed image checksum mismatch")

    if config.get("split_mode") == "drawer_alpha":
        assignment, labels, drawer_splits, heldout_alphabets = (
            make_drawer_alpha_split(
                index["records"],
                config["drawer_seed"],
                tuple(config["drawer_counts"]),
            )
        )
        records = [
            dict(
                row,
                split=assignment[row["global_class_id"]],
                global_train_label=labels.get(row["global_class_id"]),
            )
            for row in index["records"]
        ]
        drawer_splits_str = {str(k): v for k, v in drawer_splits.items()}
        manifest = dict(
            schema=2,
            split_mode="drawer_alpha",
            drawer_seed=config["drawer_seed"],
            drawer_counts=config["drawer_counts"],
            heldout_alphabets=heldout_alphabets,
            drawer_splits=drawer_splits_str,
            archives=ARCHIVES,
            images_sha256=index["images_sha256"],
            records=records,
        )
    else:
        assignment, labels = make_split(config["counts"], config["split_seed"])
        records = [
            dict(
                row,
                split=assignment[row["global_class_id"]],
                global_train_label=labels.get(row["global_class_id"]),
            )
            for row in index["records"]
        ]
        manifest = dict(
            schema=1,
            counts=config["counts"],
            split_seed=config["split_seed"],
            archives=ARCHIVES,
            images_sha256=index["images_sha256"],
            records=records,
        )

    if "augment" in config:
        manifest["augment"] = config["augment"]
    path = split_path(config)
    target = path / "manifest.json"
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError("Refusing to replace a different split manifest")
    atomic_json(target, manifest)
    return Dataset(config)


class Dataset:
    def __init__(self, config):
        self.config = config
        self.path = split_path(config)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.has_drawer_split = self.manifest.get("split_mode") == "drawer_alpha"

        if self.has_drawer_split:
            if (
                self.manifest["drawer_seed"] != config["drawer_seed"]
                or self.manifest["drawer_counts"] != config["drawer_counts"]
            ):
                raise ValueError("Dataset manifest does not match the requested drawer split")
        else:
            if self.manifest["counts"] != config["counts"] or self.manifest["split_seed"] != config["split_seed"]:
                raise ValueError("Dataset manifest does not match the requested split")

        if file_hash(Path(config["root"]) / "images.npy") != self.manifest["images_sha256"]:
            raise ValueError("Processed image checksum mismatch; rerun data preparation")
        self.split_hash = digest(self.manifest)
        self.images = np.load(Path(config["root"]) / "images.npy", mmap_mode="r")
        self.T = _validate_augment(config)

        if self.has_drawer_split:
            split_names = ("train", "icl_heldout")
        else:
            split_names = ("train", "val", "test")

        base_classes = {s: [] for s in split_names}
        base_labels = {}
        for row in self.manifest["records"][::20]:
            cid = row["global_class_id"]
            base_classes[row["split"]].append(cid)
            if row["global_train_label"] is not None:
                base_labels[cid] = row["global_train_label"]
        if self.T == 1:
            self.classes = base_classes
            self.labels = base_labels
        else:
            self.classes = {s: [] for s in split_names}
            self.labels = {}
            for split, cids in base_classes.items():
                for cid in cids:
                    for t in range(self.T):
                        vcid = cid * self.T + t
                        self.classes[split].append(vcid)
                        if cid in base_labels:
                            self.labels[vcid] = base_labels[cid] * self.T + t
        self.n_labels = len(self.labels)
        if self.T > 1:
            self._base_arrays = {}
            self._base_to_variants = {}
            for split, vcids in self.classes.items():
                pool = np.asarray(vcids)
                if len(pool) == 0:
                    self._base_arrays[split] = np.array([], dtype=np.int64)
                    self._base_to_variants[split] = {}
                    continue
                bases = np.unique(pool // self.T)
                self._base_arrays[split] = bases
                mapping = {}
                for b in bases:
                    mapping[int(b)] = pool[pool // self.T == b]
                self._base_to_variants[split] = mapping

        self.drawer_exemplars = None
        if self.has_drawer_split:
            self.drawer_exemplars = {"train": {}, "val": {}}
            for cid_str, splits in self.manifest["drawer_splits"].items():
                cid = int(cid_str)
                for ds in ("train", "val"):
                    self.drawer_exemplars[ds][cid] = splits[ds]
