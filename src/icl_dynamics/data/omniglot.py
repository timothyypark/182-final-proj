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
from .splits import make_split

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


def split_path(config):
    return Path(config["root"]) / (
        "split_" + digest({"counts": config["counts"], "seed": config["split_seed"]})[:16]
    )


def prepare(config):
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
        if self.manifest["counts"] != config["counts"] or self.manifest["split_seed"] != config["split_seed"]:
            raise ValueError("Dataset manifest does not match the requested split")
        if file_hash(Path(config["root"]) / "images.npy") != self.manifest["images_sha256"]:
            raise ValueError("Processed image checksum mismatch; rerun data preparation")
        self.split_hash = digest(self.manifest)
        self.images = np.load(Path(config["root"]) / "images.npy", mmap_mode="r")
        self.classes = {s: [] for s in ("train", "val", "test")}
        self.labels = {}
        for row in self.manifest["records"][::20]:
            cid = row["global_class_id"]
            self.classes[row["split"]].append(cid)
            if row["global_train_label"] is not None:
                self.labels[cid] = row["global_train_label"]
        self.n_labels = len(self.labels)
