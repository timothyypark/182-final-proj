"""Export model weights (no optimizer state) for the attention LR x control LR grid, for sharing.

Layout written under OUT:
    attn{A}_ctrl{C}/seed{S}/step_XXXXXX.safetensors   (or .pt if safetensors is unavailable)
    attn{A}_ctrl{C}/seed{S}/config.json                (the run's resolved config)
    attn{A}_ctrl{C}/seed{S}/validation.jsonl           (the run's eval log)
    index.json                                          (one row per run: LRs, seed, run dir, steps)

Usage (on the machine with checkpoints):
    python scripts/export_weights.py runs/drawer_bursty50 ~/hf_export
"""

import json
import re
import shutil
import sys
from pathlib import Path

import torch

try:
    from safetensors.torch import save_file
except ImportError:
    save_file = None

ATT = [1e-4, 3e-4, 1e-3, 3e-3]
CTRL = [3e-5, 1e-4, 3e-4, 1e-3]
SEEDS = [0, 1]

root, out = Path(sys.argv[1]), Path(sys.argv[2]).expanduser()
out.mkdir(parents=True, exist_ok=True)
index = []
for run in sorted({p.parent.parent for p in root.glob("**/checkpoints/latest.pt")}):
    cfg = json.loads((run / "config.json").read_text())
    a, c, s = cfg["optimizer"]["lr"], cfg["optimizer"]["control"]["lr"], cfg["seeds"]["initialization"]
    if not (any(abs(a - x) < 1e-12 for x in ATT) and any(abs(c - x) < 1e-12 for x in CTRL) and s in SEEDS):
        continue
    dest = out / f"attn{a:g}_ctrl{c:g}" / f"seed{s}"
    dest.mkdir(parents=True, exist_ok=True)
    steps = []
    for path in sorted((run / "checkpoints").glob("*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        step = state["global_step"]
        if path.name != "latest.pt":
            assert step == int(re.search(r"step_(\d+)", path.name).group(1)), path
        if step in steps:
            continue  # latest.pt usually duplicates the final saved step
        weights = {k: v.contiguous() for k, v in state["model_state"].items()}
        if save_file is not None:
            save_file(weights, str(dest / f"step_{step:06d}.safetensors"))
        else:
            torch.save(weights, dest / f"step_{step:06d}.pt")
        steps.append(step)
    for name in ("config.json", "validation.jsonl"):
        shutil.copy(run / name, dest / name)
    index.append(dict(attention_lr=a, control_lr=c, seed=s, folder=str(dest.relative_to(out)),
                      source_run=str(run), steps=sorted(steps)))
    print(dest.relative_to(out), len(steps), "checkpoints", flush=True)
(out / "index.json").write_text(json.dumps(sorted(index, key=lambda r: (r["attention_lr"], r["control_lr"], r["seed"])),
                                           indent=1) + "\n")
print("runs exported:", len(index), "format:", "safetensors" if save_file else "pt")
