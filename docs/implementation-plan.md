> **Historical:** this describes the original end-to-end ResNet design, not the setup used for the results. Start with `docs/OVERVIEW.md`.

# Omniglot ICL vs. IWL — Full Training Implementation Plan

## 1. Objective

Build a reproducible PyTorch research repository to investigate how different optimizers affect the emergence and development of in-context learning (ICL) versus in-weights learning (IWL).

The implementation must support:

- A jointly trained ResNet image encoder and GPT-2-style causal Transformer.
- Omniglot classification using bursty and non-bursty sequences.
- AdamW, SGD with momentum, and Muon.
- Configurable model architecture and experimental parameters.
- Deterministic data sampling and shared initializations.
- Checkpointing and resuming training.
- ICL, IWL, and context-override evaluations.
- Automated experiment launches and training-curve generation.

**Definition of done:** Starting from a fresh clone, an agent can install dependencies, prepare Omniglot, run the actual model under any of the three optimizers, save and resume checkpoints, and evaluate and compare the results.

---

## 2. Experimental configuration

### 2.1 Dataset

Use the original Omniglot images from:

https://github.com/brendenlake/omniglot/tree/master/python

The dataset contains 1,623 handwritten character classes with 20 images per class.

Create a new character-class-level split:

| Split | Classes | Purpose |
|---|---:|---|
| Training | 1,055 | Model optimization and IWL |
| Validation | 162 | Checkpoint and hyperparameter selection |
| Test | 406 | Final unseen-class ICL evaluation |

All 20 images belonging to a character must remain in the same split.

Assign each training class a fixed label in the range `0..1054`.

The model therefore predicts over **1,055 global training labels**. This differs from the 1,600-label original-paper setup.

Include a separate paper-replication configuration using 1,600 training classes and 23 held-out classes. Do not mix results from the two splits.

### 2.2 Initial model

| Parameter | Value |
|---|---|
| Architecture | GPT-2-style decoder-only |
| Layers | 3 |
| Attention heads | 8 |
| Hidden dimension | 64 |
| MLP dimension | 256 |
| Image encoder | Small jointly trained ResNet |
| Context images | 8 |
| Query images | 1 |
| Sequence tokens | 17 |
| Loss | Query-only cross-entropy |

Use the small reference-style ResNet with two residual blocks per stage and channels `(16, 32, 32, 64)`.

Make depth configurable for 3, 6, and 12 layers.

Do not use pretrained ResNet weights for the primary experiment.

### 2.3 Training sequences

**Bursty training**

Sample eight labeled support examples containing:

- Three examples of the query class.
- Three examples of another, distinct distractor class.
- Two examples from other classes.

Shuffle support order, then append a different image of the query class.

Use fixed global labels during training.

**Non-bursty training**

Sample eight support examples approximately independently from the training-class distribution, followed by a query.

Implement IID sampling separately from guaranteed no-support sampling, since they represent different tasks.

**ICL evaluation**

Sample two unseen character classes, four labeled examples of each, and a separate query example from one of those classes.

Assign temporary labels `0` and `1`, randomly swapping the mapping across episodes.

Do not update model weights during evaluation.

### 2.4 Main optimizer experiments

The independent variable is the optimizer used for eligible Transformer attention and MLP weight matrices.

| Parameter group | AdamW run | SGD run | Muon run |
|---|---|---|---|
| Transformer hidden-layer matrices | AdamW | SGD + momentum | Muon |
| ResNet encoder | AdamW | AdamW | AdamW |
| Embeddings | AdamW | AdamW | AdamW |
| LayerNorm, biases | AdamW | AdamW | AdamW |
| Output classification head | AdamW | AdamW | AdamW |

The matrix grouping must be explicit. Do not blindly apply Muon to every two-dimensional tensor.

Start with weight decay zero to reduce confounding regularization differences, then investigate regularization separately.

Tune learning rates independently for each optimizer using an equal validation-only tuning budget.

---

## 3. Repository structure

```text
icl-optimizer-dynamics/
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
│
├── configs/
│   ├── datasets/
│   │   ├── omniglot_65_10_25.yaml
│   │   └── omniglot_paper1600.yaml
│   ├── models/
│   │   ├── gpt_3l_64d.yaml
│   │   ├── gpt_6l_64d.yaml
│   │   └── gpt_12l_64d.yaml
│   ├── optimizers/
│   │   ├── adamw.yaml
│   │   ├── sgd_momentum.yaml
│   │   └── muon.yaml
│   └── experiments/
│       ├── bursty50.yaml
│       └── bursty100.yaml
│
├── src/icl_dynamics/
│   ├── cli.py
│   ├── config.py
│   ├── data/
│   │   ├── omniglot.py
│   │   ├── splits.py
│   │   ├── episodes.py
│   │   └── eval_banks.py
│   ├── models/
│   │   ├── resnet.py
│   │   ├── transformer.py
│   │   └── classifier.py
│   ├── optim/
│   │   ├── factory.py
│   │   ├── groups.py
│   │   └── schedules.py
│   ├── training/
│   │   ├── runner.py
│   │   ├── checkpoints.py
│   │   └── tracking.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── runner.py
│   └── analysis/
│       └── plots.py
│
├── scripts/
│   └── launch_phase1.sh
├── tests/
├── data/
├── runs/
└── reports/
```

Use PyTorch, Python 3.11+, and `uv` for environment and dependency management.

Pin a tested PyTorch version with a compatible Muon implementation and commit the dependency lockfile.

Ignore raw datasets, processed image arrays, and model checkpoints in Git.

---

## 4. Data implementation

### 4.1 Omniglot loader

Implement `data/omniglot.py`.

It must:

1. Download `images_background.zip` and `images_evaluation.zip`.
2. Validate downloads and extract the images.
3. Index characters by stable alphabet/character identifiers.
4. Assign every character a canonical global class ID.
5. Record the 20 original exemplars per character.
6. Store images in a lossless processed image array.
7. Preserve source archive and alphabet metadata.

Keep images at 105 × 105 resolution by default.

Create a canonical manifest containing:

```text
global_class_id
alphabet
character_name
source_archive
exemplar_id
image_offset
split
global_train_label
```

### 4.2 Deterministic class splitting

Implement `data/splits.py`.

Generate the 1,055/162/406 partition with a fixed split seed. Save the manifest to disk.

Include a checksum of the manifest in every training run.

Verify that no class belongs to more than one split and that all 20 exemplars of each class are assigned together.

### 4.3 Episode generation

Implement `data/episodes.py`.

The sampler must generate training episodes dynamically rather than precomputing the complete training dataset.

Define the shared interface:

```python
@dataclass
class EpisodeBatch:
    images: torch.Tensor
    # [batch_size, 9, 1, 105, 105]

    context_labels: torch.Tensor
    # [batch_size, 8]

    targets: torch.Tensor
    # [batch_size]

    class_ids: torch.Tensor
    # [batch_size, 9]

    exemplar_ids: torch.Tensor
    # [batch_size, 9]

    candidate_labels: torch.Tensor | None
    # [batch_size, 2] for binary ICL evaluation
```

Support the following episode generators:

```python
sample_bursty_episode(...)
sample_nonbursty_episode(...)
sample_no_support_episode(...)
sample_icl_episode(...)
sample_context_override_episode(...)
```

Each must return data consistent with the shared training or evaluation contract.

### 4.4 Reproducibility

Generate each training episode deterministically from:

```text
data_seed
global_step
batch_element_index
```

Do not allow the optimizer or dataloader worker scheduling to change the episode sequence.

For a given seed and step, every optimizer must receive the same support images, query image, and labels.

### 4.5 Evaluation banks

Implement `data/eval_banks.py`.

Generate fixed episode banks for validation and final testing. Save image/class indices and temporary label mappings, not duplicated image tensors.

Use separate seeds for validation and test banks.

The evaluation runner must load these unchanged banks for every optimizer and checkpoint.

---

## 5. Model implementation

### 5.1 ResNet encoder

Implement `models/resnet.py`.

Reproduce the small ResNet architecture used in the original image-based research, including its residual stages and output embedding dimension.

The encoder should map an image to a 64-dimensional embedding:

```python
image_embedding = resnet(images)
```

Train the encoder jointly with the Transformer.

Document any differences between the PyTorch implementation and the original JAX implementation, especially normalization, stride, and pooling behavior.

### 5.2 Transformer

Implement `models/transformer.py`.

The Transformer should contain:

- Multi-head causal self-attention.
- Feed-forward MLP layers.
- Residual connections.
- Layer normalization.
- Sinusoidal positional encodings.
- Configurable layer count, width, and number of heads.

The model must strictly enforce causal attention.

### 5.3 Classification model

Implement `models/classifier.py`.

Encode eight support images and one query image, then interleave support image and label embeddings:

```text
Image1, Label1,
Image2, Label2,
...
Image8, Label8,
QueryImage
```

Run this 17-token sequence through the causal Transformer.

Apply a classification head to the query's final hidden state.

```python
logits = model(
    images,
    context_labels,
)
```

Output:

```text
[batch_size, 1055]
```

The correct query label must not enter the model's input.

Only query-label cross-entropy contributes to the initial training loss.

---

## 6. Optimizer implementation

Implement `optim/factory.py`, `groups.py`, and `schedules.py`.

Create one factory:

```python
optimizer_bundle = build_optimizers(
    model=model,
    config=optimizer_config,
)
```

The factory must identify Transformer attention and MLP matrices eligible for the treatment optimizer.

All remaining parameters, including ResNet and embeddings, use the common control optimizer.

Create a wrapper supporting:

```python
optimizer_bundle.zero_grad()
optimizer_bundle.step()
optimizer_bundle.state_dict()
optimizer_bundle.load_state_dict(...)
```

Support AdamW, momentum SGD, and Muon.

Use explicit parameter-group membership tests to verify that every trainable parameter belongs to exactly one group.

Support optimizer-specific learning rates and schedules, while keeping shared settings consistent where scientifically appropriate.

Record all optimizer hyperparameters in the resolved experiment configuration.

---

## 7. Training implementation

Implement `training/runner.py`.

All optimizer experiments must use the same training runner.

The essential training step is:

```python
model.train()

batch = sample_training_batch(
    step=global_step,
    seed=data_seed,
)

optimizers.zero_grad(set_to_none=True)

logits = model(
    batch.images,
    batch.context_labels,
)

loss = F.cross_entropy(
    logits,
    batch.targets,
)

loss.backward()

# Apply configured gradient clipping.
optimizers.step()
schedulers.step()
```

The production version must also support gradient accumulation, optional mixed precision, nonfinite-loss detection, and logging.

### 7.1 Training configuration

Use these initial values:

```yaml
training:
  max_steps: 100000
  batch_size: 32

  warmup_steps: 4000
  schedule: inverse_sqrt
  gradient_clip_norm: 0.25

  log_every: 100
  eval_every: 2000

  checkpoint_every: 10000
  checkpoint_early:
    - 0
    - 1000
    - 2000
    - 5000
```

All settings must be configurable and written to the run directory.

Training should not stop whenever a checkpoint is created. Checkpoints are periodic snapshots.

### 7.2 Checkpointing

Implement `training/checkpoints.py`.

Each checkpoint must include:

```text
model_state
optimizer_states
scheduler_states
mixed_precision_scaler_state
global_step
resolved_config
initialization_seed
training_data_seed
evaluation_seed
RNG_states
dataset_split_hash
evaluation_bank_hashes
parameter_group_manifest
git_commit
```

Save checkpoints atomically.

Resume from the exact next optimizer step, preserving the same training episode stream and scheduler progression.

Include a crash-and-resume test comparing interrupted training with uninterrupted training under the same deterministic runtime.

---

## 8. Evaluation

Implement `evaluation/runner.py` and `metrics.py`.

Every checkpoint must be independently evaluable.

### Required metrics

| Evaluation | Purpose |
|---|---|
| Held-out ICL | Classification of unseen validation/test characters using contextual examples |
| Familiar-class ICL | Following new contextual mappings for known characters |
| IWL | Fixed-label prediction of known classes with no matching support |
| Context override | Following contextual labels that contradict memorized mappings |
| No-context control | Checking for shortcut-based or context-independent behavior |

For 2-way ICL, report restricted 2-class accuracy, full-vocabulary top-1 accuracy, and probability mass on the two candidate labels.

For IWL, report full-vocabulary accuracy.

Keep validation separate from final testing.

Use validation to select learning rates, checkpoints, and architecture. Use the test split only after those decisions are frozen.

---

## 9. Experiment launcher

Implement a command-line interface that supports data preparation, training, evaluation, resuming, experiment sweeps, and plotting.

The following commands are the **required interface to implement**, not commands that already work before the repository is built.

### Environment and data

```bash
uv sync

uv run python -m icl_dynamics.cli prepare-data \
  --config configs/experiments/bursty50.yaml

uv run python -m icl_dynamics.cli make-eval-banks \
  --config configs/experiments/bursty50.yaml

uv run pytest -q
```

### Single-optimizer training

```bash
uv run python -m icl_dynamics.cli train \
  --config configs/experiments/bursty100.yaml \
  --optimizer adamw \
  --seed 0 \
  --max-steps 10000
```

### Full individual training runs

```bash
uv run python -m icl_dynamics.cli train \
  --config configs/experiments/bursty50.yaml \
  --optimizer sgd_momentum \
  --seed 0 \
  --max-steps 100000

uv run python -m icl_dynamics.cli train \
  --config configs/experiments/bursty50.yaml \
  --optimizer muon \
  --seed 0 \
  --max-steps 100000
```

### Launch the complete experiment matrix

```bash
uv run python -m icl_dynamics.cli sweep \
  --experiments bursty50,bursty100 \
  --optimizers adamw,sgd_momentum,muon \
  --seeds 0,1,2
```

The sweep launcher must create an independent run directory for each combination and support safe resuming.

It should launch runs sequentially by default, with optional integration into a cluster scheduler later.

### Evaluate and plot

```bash
uv run python -m icl_dynamics.cli eval \
  --run-dir runs/<run_id> \
  --split val \
  --checkpoint step_010000

uv run python -m icl_dynamics.cli plot \
  --runs-dir runs \
  --output reports/phase1
```

---

## 10. Training run matrix

### Pilot stage

Train one 3-layer, width-64, eight-head model using AdamW and 100% bursty data.

Start with 10,000 steps and check that training and evaluation behave correctly.

Continue to 100,000 steps if the pilot passes.

If ICL fails to emerge, investigate the implementation and training distribution first. Then test six or twelve layers.

Do not launch the main optimizer comparison until a usable architecture and training protocol have been established.

### Main experiments

| Condition | Optimizers | Seeds | Maximum initial steps |
|---|---|---|---|
| 100% bursty | AdamW, SGD, Muon | 0, 1, 2 | 100k |
| 50% bursty | AdamW, SGD, Muon | 0, 1, 2 | 100k |

This produces **18 main training runs**, plus pilot runs and optimizer learning-rate tuning.

Within each paired seed, every optimizer must start from identical model weights and receive identical training episodes.

The first 100k steps are an initial observation horizon. Extend matched runs if needed to investigate long-term ICL transience.

### Suggested run organization

```text
runs/
├── bursty50/
│   └── gpt_3l_64d/
│       ├── adamw/
│       │   └── seed_0/
│       ├── sgd_momentum/
│       │   └── seed_0/
│       └── muon/
│           └── seed_0/
└── bursty100/
    └── gpt_3l_64d/
        ├── adamw/
        ├── sgd_momentum/
        └── muon/
```

Inside each seed directory, create a configuration-hash subdirectory containing the resolved configuration, metrics, checkpoints, and evaluation outputs.

Never silently overwrite an existing experiment.

---

## 11. Required testing and acceptance criteria

### Data tests

- All 1,623 classes are accounted for.
- Each class contains its 20 original exemplars.
- No overlap between train, validation, and test classes.
- Every episode contains eight support images and one query.
- Bursty sequences satisfy the exact 3/3/2 requirement.
- Support and query images are distinct where required.
- Label assignments and evaluation banks are reproducible.
- Different optimizers receive identical batches for paired runs.

### Model tests

- Correct 17-token sequence.
- Correct output dimensions.
- Causal attention masking is verified.
- The query target never leaks into the input.
- ResNet and Transformer receive gradients.
- Loss and gradients remain finite in a smoke test.
- A tiny fixed dataset can be overfitted.

### Optimizer tests

- Identical initial weights for paired runs.
- Every parameter assigned to exactly one optimizer.
- Muon updates only eligible matrices.
- Shared control groups remain identical.
- All three optimizers update their assigned weights.
- Correct saving and restoring of optimizer state.

### Training tests

- A genuine model completes 100 training steps.
- Each optimizer completes an end-to-end 1,000-step test.
- Periodic validation and checkpointing execute.
- A stopped run can resume correctly.
- Training metrics are written to disk.
- Checkpoints can be evaluated independently.
- Experiment plots can be generated from saved results.

### Launch readiness

The full optimizer experiment is ready when:

1. The AdamW reference model can learn the training task.
2. ICL, IWL, and override evaluation procedures pass their known-answer tests.
3. Data and initialization pairing across optimizers is verified.
4. All three optimizers complete training and checkpoint/resume tests.
5. The run launcher produces independently tracked, comparable experiments.

---

## 12. Implementation order

**PR 1 — Environment and dataset**

Create the installable package, configuration system, data downloader, image index, deterministic class split, and tests.

**PR 2 — Episode generation**

Implement bursty/non-bursty training samplers, ICL/IWL episode samplers, immutable evaluation banks, and leakage tests.

**PR 3 — Real model**

Implement the jointly trained ResNet, causal Transformer, interleaved image-label inputs, classification head, and model tests.

**PR 4 — Optimizers and training engine**

Implement AdamW/SGD/Muon, explicit parameter grouping, schedules, logging, checkpointing, and exact-resume support.

**PR 5 — Evaluation and execution**

Implement the complete evaluation suite, sweep launcher, configuration matrix, and learning-curve plotting.

After PR 5, execute the pilot and then the validated full optimizer study.

## 13. References

- Original Omniglot: https://github.com/brendenlake/omniglot/tree/master/python
- Singh et al. (2023): https://arxiv.org/abs/2311.08360
- Singh research repository: https://github.com/aadityasingh/icl-dynamics
- DeepMind ICL repository: https://github.com/google-deepmind/emergent_in_context_learning
- Alternative PyTorch implementation: https://github.com/jelenab98/unlocking_icl
- PyTorch Muon documentation: https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html

**Final deliverable:** A reproducible, fully executable training repository that supports the actual Omniglot classification task, jointly trained visual encoder and Transformer, three selectable optimizers, both burstiness conditions, checkpointed training runs, and ICL/IWL evaluation.
