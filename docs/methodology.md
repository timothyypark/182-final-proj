> **Historical:** this describes the original end-to-end ResNet design, not the setup used for the results. Start with `docs/OVERVIEW.md`.

# Methodology and reference audit

The implementation plan supplied by the user is preserved as `docs/implementation-plan.md`.

## Source and architecture

Reference inspected: `google-deepmind/emergent_in_context_learning`, commit `eba75a4208b8927cc1e981384a2cc7e014677095`, particularly `modules/resnet.py`, `modules/embedding.py`, and `modules/transformer_core.py`. Original research references include Singh et al. (2023), https://arxiv.org/abs/2311.08360 and https://github.com/aadityasingh/icl-dynamics. This code is an independent PyTorch implementation; it does not assert numerical equivalence to JAX or reproduce the full published protocol.

The visual encoder follows the inspected reference's default **bottleneck** ResNet V1: 7×7, stride-2, 64-channel stem; BatchNorm/ReLU; 3×3 stride-2 max pool; two blocks in each of four stages with output channels (16,32,32,64), first-block strides (1,2,2,2), and a projection shortcut at the start of every stage. Bottlenecks reduce channels by four, with stride on the middle 3×3 convolution and zero-initialized final BatchNorm scale. SAME padding is explicitly computed, including asymmetric padding for even-sized inputs; spatial global average pooling produces 64 features. A linear projection supports configurable Transformer widths.

BatchNorm uses epsilon 1e-5 and PyTorch momentum 0.1, corresponding to the reference decay 0.9. PyTorch running-variance estimation and initialization differ from Haiku. Convolutions use PyTorch default initialization; Transformer linear/embedding weights use normal standard deviation 0.02. No pretrained weights or image augmentation are used. Pixels are losslessly stored as uint8 and converted to [0,1] grayscale, without inversion.

As in the reference, the encoder batches all nine images together, so training BatchNorm statistics are shared across examples/timesteps. The **Transformer attention** is strictly causal; we do not claim that training-time encoder BatchNorm has per-token causality. Evaluation uses fixed running statistics and does not update weights or buffers. No-context evaluation encodes only the query, with its original final positional encoding.

The Transformer is pre-LayerNorm with final LayerNorm, fused QKV projection, causal scaled dot-product attention, GELU MLP, and residual dropout (default zero). Sinusoidal positional encodings use base 30 and concatenated sine/cosine halves as in the inspected embedder, rather than GPT-2's learned positions. QKV is a single eligible matrix for Muon; attention output and the two MLP matrices are the other eligible matrices per block. This explicit choice should remain fixed across comparisons.

## Episodes and labels

Global class IDs sort source archive/alphabet/character. Split assignment is a seeded random permutation of classes; training labels follow sorted training class IDs. Every class retains all 20 original exemplars. Each manifest row records the original archive/path and flattened image offset; the complete manifest and image-array checksum are included in reproducibility records.

Bursty support contains exactly 3 query-class, 3 distractor-class, and 1 example each of two further distinct classes. IID support/query class sampling is uniform with replacement; guaranteed-no-support sampling explicitly excludes the query class. Within each episode, exemplars of a repeated class are drawn without replacement. Thus the IID setting is IID over classes, with within-class image uniqueness. Every query image differs from its support exemplars.

All random episode choices derive solely from `(data_seed, optimizer_step, effective_batch_element_index)`. Microbatches use disjoint index ranges. Models do not receive class IDs, exemplar IDs, query targets, or candidate labels as inputs. The forward signature receives images and eight support labels only.

Held-out ICL uses two validation/test classes, four supports each and one distinct query, with a random bijection onto temporary labels {0,1}. Familiar ICL applies the same protocol to training classes. For override, choose two training classes A/B and exchange their fixed global labels, guaranteeing contradiction for every support and query. Report both following-context and memorized-label accuracies. IWL uses training classes and guaranteed absence of matching support. Query-only controls reuse exact held-out ICL and IWL queries. Chance restricted ICL accuracy is 50%; full-vocabulary accuracy and candidate mass must also be inspected, since selecting only labels 0/1 can disguise poor global calibration.

Validation/test banks use separate seeds and indices only. The 1600-class configuration has no held-out validation classes, so its validation metrics cannot establish unseen-class ICL or support held-out LR tuning. Resolve that design before a paper-replication study. Never pool it with the primary split.

## Class augmentation

Each of the 1,623 base Omniglot characters yields T=8 virtual classes via geometric transforms: rotation by k*90 degrees counterclockwise (k in {0,1,2,3}) followed optionally by a left-right flip. Transform index t maps to rotation k = t % 4 and flip when t // 4 == 1. Each virtual class has the same 20 exemplars as its base character, transformed identically. Virtual class ID: vcid = base_cid * T + t. Training labels follow the same expansion: train_label = base_train_label * T + t, yielding 8,440 training labels with the [1055,162,406] base split.

Splits are defined by base character: all 8 transforms of a base character land in the same split (train/val/test). The split_path digest includes the augment configuration, so augmented and non-augmented datasets produce distinct manifests and banks.

Within each episode, distinct virtual class slots must also have distinct base characters (vcid // T). This prevents an episode from containing, say, the 0-degree and 90-degree rotations of the same character as nominally different classes. This is a deliberate deviation from Chan et al. (2022), whose open-source code (`google-deepmind/emergent_in_context_learning`, `datasets/data_generators.py`, `_apply_image_augmentations`) does not enforce this constraint. When T=1 (no augmentation), the constraint is vacuous and no additional RNG draws occur, preserving exact backward compatibility.

References: Chan et al. (2022) Appendix A describes the rotation/flip augmentation protocol. Singh et al. (2023) Section 4.2 uses 12,800 virtual classes. Singh et al. (2025) Section 2.2 uses 12,984 virtual classes. More classes strengthen in-context learning and slow the transition to in-weights learning; no reference demonstrates ICL transience within 100k training steps (the decline reported by Singh 2023 occurs over millions of steps).

## Optimization and reproducibility

Only attention/MLP weight matrices receive the selected treatment optimizer. Everything else uses an independent common AdamW optimizer with identical settings across treatments; its actual states naturally diverge with gradients. Weight decay defaults to zero. Native PyTorch 2.9.1 Muon uses five Newton–Schulz steps, momentum 0.95, Nesterov, and `adjust_lr_fn=original`. Fused QKV treatment and Muon's LR adjustment are recorded choices, not claims that equal numeric learning rates mean equal update magnitudes.

Warmup update k uses `base_lr * k / warmup_steps`; after warmup, inverse-square-root decay uses `base_lr * sqrt(warmup_steps/k)`. The alternative constant schedule still warms up when configured. Both optimizers share the schedule shape but retain their configured base rates. Global gradient clipping occurs after accumulation and unscaling. Nonfinite losses/gradients fail before either optimizer steps. FP16 uses a scaler; an overflow deliberately aborts instead of skipping one half of the optimizer bundle.

Exact resume is defined on the same deterministic runtime, hardware, precision, and dependency versions. The suite compares every model tensor, optimizer and scheduler state, scaler state, and RNG state with dropout and accumulation enabled. Checkpoints store the count of completed optimizer updates, so the next batch starts at that count. Bitwise equivalence across CPU/GPU or library versions is not promised. Source hashes are recorded even when the new repository has no Git commit; `git_commit` is then null rather than a fabricated revision.
