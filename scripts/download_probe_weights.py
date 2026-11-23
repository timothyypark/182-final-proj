"""Download only the three selected checkpoint files and matched metadata.

Read-only public HTTPS; retains the immutable Hugging Face revision and SHA256s.
A proxy denial must be resolved in environment settings, never bypassed.
"""

import json
import urllib.request
from pathlib import Path

from icl_dynamics.data.omniglot import atomic_json, file_hash

REPO = "Bnobvey/icl-lr-race-omniglot"
FOLDER = "attn0.001_ctrl0.0003/seed0"
OUT = Path("hf_weights") / FOLDER
FILES = [
    "config.json",
    "validation.jsonl",
    "step_000000.safetensors",
    "step_010011.safetensors",
    "step_625000.safetensors",
]


def main():
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}", timeout=30) as response:
        info = json.load(response)
    revision = info["sha"]
    assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
    available = {r["rfilename"] for r in info["siblings"]}
    missing = [f for f in FILES if f"{FOLDER}/{f}" not in available]
    if missing:
        raise RuntimeError(
            f"Selected saved artifacts absent: {missing}. Do not substitute random initialization."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in FILES:
        with urllib.request.urlopen(
            f"https://huggingface.co/{REPO}/resolve/{revision}/{FOLDER}/{name}", timeout=60
        ) as response:
            temporary = OUT / (name + ".partial")
            total = 0
            with temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 32 * 1024 * 1024:
                        raise RuntimeError("Unexpected artifact size exceeds bounded download")
                    stream.write(chunk)
        temporary.replace(OUT / name)
        hashes[name] = file_hash(OUT / name)
        print(name, total, hashes[name], flush=True)
    atomic_json(
        OUT / "artifact_manifest.json", dict(repo=REPO, revision=revision, folder=FOLDER, sha256=hashes)
    )


if __name__ == "__main__":
    main()
