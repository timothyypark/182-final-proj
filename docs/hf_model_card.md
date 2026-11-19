---
tags:
- in-context-learning
- omniglot
- transformer
- training-dynamics
---

# ICL vs IWL learning-rate grid: 2-layer attention-only transformers on Omniglot

This repo holds the checkpoints for the attention-LR × control-LR grid in our CS 182 project on why learning rate
changes in-context learning (ICL) versus in-weights learning (IWL).

- **Code, configs, metrics and write-up:** https://github.com/timothyypark/182-final-proj (branch `bnovey`; the
  repo may be private). See `docs/drawer-results.md` (Experiment 2) and `docs/race-model.md`.

## What's here

- **32 models:** attention LR {1e-4, 3e-4, 1e-3, 3e-3} × control LR {3e-5, 1e-4, 3e-4, 1e-3} × seeds {0, 1}.
- **40 checkpoints per model:** log-spaced from step 0 to 502k, plus the final step 625k.
- **Weights only.** No optimizer state is included.

```
attn{A}_ctrl{C}/seed{S}/
    step_000000.safetensors ... step_625000.safetensors
    config.json         # full resolved training config for the run
    validation.jsonl    # evaluation log (every 3,125 steps)
index.json              # one row per run: LRs, seed, folder, available steps
```

- **"Attention LR"** is the AdamW LR on the attention q/k/v/o matrices.
- **"Control LR"** is the AdamW LR on everything else: the image feature projection, label embedding, position
  embedding, LayerNorms, and output head.

## Setup

- **Data:** Omniglot with 8× augmentation (4 rotations × flip). Frozen ImageNet ResNet18 features (512-d) are the
  image inputs.
  - Train characters: the 30 "background" alphabets, 964 characters → 7,712 labels. Each character's 20 drawings
    are split 14 train / 6 held out.
  - Held-out ICL characters: the 20 "evaluation" alphabets.
- **Sequences:** 2 context (image, label) pairs + a query image. 50% of training sequences are bursty: the query's
  class is in context.
- **Model:** 2-layer attention-only transformer, width 64, 8 heads. 1.06M parameters, most of them in the label
  embedding and output head.
- **Training:** AdamW, constant LR, no weight decay, batch 32, 625k steps.

## Loading a checkpoint

The model class is `SinghClassifier` in `src/icl_dynamics/models/singh_transformer.py` in the GitHub repo.

```python
import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from icl_dynamics.models.singh_transformer import SinghClassifier  # from the GitHub repo

repo = "Bnobvey/icl-lr-race-omniglot"
folder = "attn0.001_ctrl0.0003/seed0"
cfg = json.load(open(hf_hub_download(repo, f"{folder}/config.json")))
model = SinghClassifier(cfg["model"], n_labels=7712)
model.load_state_dict(load_file(hf_hub_download(repo, f"{folder}/step_625000.safetensors")))
```

To rebuild the inputs (features and eval banks), follow the commands in the GitHub repo's runbook, using
`configs/experiments/drawer_bursty50.yaml`.

## Main findings

- **Lower edge of the ICL window.** Whether ICL emerges depends on the ratio attention LR / control LR. ICL appears
  once the attention LR is about 3× the control LR or more.
- **IWL timing.** IWL onset scales roughly with 1 / control LR.
- **Upper edge.** At attention LR 3e-3, the attention weight norms grow quickly and both ICL and IWL slow down.
- **Caveat.** GPU training here was not bit-for-bit deterministic, so retraining from the configs gives close but not
  identical runs.
