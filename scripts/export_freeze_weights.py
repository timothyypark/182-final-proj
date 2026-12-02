"""Export model weights (no optimizer state) for the freeze-intervention runs and their extra-seed baselines.

Same layout as scripts/export_weights.py, with the intervention in the folder name:
    attn{A}_ctrl{C}_{freeze-<group>@<step> | baseline}/seed{S}/step_XXXXXX.safetensors
    .../config.json, .../validation.jsonl
    index.json   (one row per run: LRs, freeze, seed, steps, whether the run reached 625k steps)

"control" = every parameter except the attention q/k/v/o matrices; "treatment" = the attention matrices.

    python scripts/export_freeze_weights.py runs/drawer_bursty50 exports/freeze_weights
"""

import json
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

FULL = 625_000
root, out = Path(sys.argv[1]), Path(sys.argv[2]).expanduser()
out.mkdir(parents=True, exist_ok=True)
index = []
for run in sorted({p.parent.parent for p in root.glob("**/checkpoints/latest.pt")}):
    cfg = json.loads((run / "config.json").read_text())
    a, c, s = cfg["optimizer"]["lr"], cfg["optimizer"]["control"]["lr"], cfg["seeds"]["initialization"]
    fz = cfg["training"].get("freeze")
    if fz is None and s in (0, 1):
        continue  # seeds 0-1 baselines are the released grid runs
    group = {"control": "control", "treatment": "attention"}[fz["group"]] if fz else None
    tag = f"freeze-{group}@{fz['at_step']}" if fz else "baseline"
    dest = out / f"attn{a:g}_ctrl{c:g}_{tag}" / f"seed{s}"
    dest.mkdir(parents=True, exist_ok=True)
    steps = []
    for path in sorted((run / "checkpoints").glob("*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        step = state["global_step"]
        if step in steps:
            continue
        save_file({k: v.contiguous() for k, v in state["model_state"].items()}, str(dest / f"step_{step:06d}.safetensors"))
        steps.append(step)
    for name in ("config.json", "validation.jsonl"):
        shutil.copy(run / name, dest / name)
    index.append(dict(attention_lr=a, control_lr=c, freeze_group=group, freeze_at_step=fz["at_step"] if fz else None,
                      seed=s, folder=str(dest.relative_to(out)), steps=sorted(steps),
                      complete=max(steps) >= FULL))
    print(dest.relative_to(out), len(steps), "checkpoints, last", max(steps), flush=True)
(out / "index.json").write_text(json.dumps(sorted(index, key=lambda r: r["folder"]), indent=1) + "\n")
print("runs exported:", len(index))
