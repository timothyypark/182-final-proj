# Why LR changes ICL vs IWL: drawer/alphabet split results

Data, figures and scripts: `results/drawer50/` (`figs/` 1-8), `scripts/plot_drawer50.py`, `scripts/plot_lr2d.py`,
`scripts/eval_step0.py`, `scripts/eval_checkpoints.py`.

## Setup

- **Data:** 8x augmented Omniglot, frozen ImageNet ResNet18 features.
  - Train characters: the 30 "background" alphabets (964 characters, 7,712 labels). Each character's 20 drawings are split 14 train / 6 held out.
  - Held-out ICL characters: the 20 "evaluation" alphabets (659 characters).
- **Model and training:** 2-layer attention-only transformer, 2 context pairs, 50% bursty, AdamW, constant LR, 625k steps, batch 32.
- **Two learning rates:**
  - "Attention LR" applies to the attention q/k/v/o matrices.
  - "Control LR" applies to everything else (embeddings, output layer, norms).
- **Evals,** 5,000 episodes each:
  - `icl_heldout`: held-out alphabets.
  - `icl_known`: train characters, held-out drawings.
  - `iwl_train`: training drawings.
  - `iwl_val`: held-out drawings.
  - `ciwl_val` and `flip_val`: held-out drawings.
  - ICL, CIWL and Flip are scored over the 2 context labels (chance 0.5). IWL is scored over all labels (chance ≈0).

## Experiment 1: attention-LR sweep (control LR 3e-4)

6 attention LRs (3e-5 to 1e-2) × seeds 0-2, 18 runs. Figures 1-3, 7 and 8.

| Attention LR | Peak held-out ICL | Final IWL, training drawings | Final IWL, held-out drawings |
|---|---|---|---|
| 3e-5 | 0.51 | 0.94 | 0.34 |
| 1e-4 | 0.52 | 0.94 | 0.35 |
| 3e-4 | 0.70 [0.52-0.80] | 0.93 | 0.36 |
| 1e-3 | 0.89 [0.87-0.92] | 0.92 | 0.35 |
| 3e-3 | 0.62 [0.56-0.69] | 0.62 | 0.33 |
| 1e-2 | 0.52 | 0.40 | 0.25 |

- **ICL only appears in a window around 1e-3, and it always fades.**
  - Held-out-alphabet ICL tracks known-character ICL almost exactly, so the ICL is a general matching mechanism.
- **Most of IWL is memorizing specific drawings.**
  - IWL on held-out drawings plateaus at about 0.36 by around 150k steps.
  - IWL on training drawings keeps climbing to about 0.93.
- **ICL onset does not scale like 1/LR.** At 1e-3 and 3e-4, ICL reaches 0.6 within 4-8k steps. At 3e-5 and 1e-4 it never appears, even though a 1/LR scaling would put it well inside 625k steps.
- **High attention LR slows the whole model, not just ICL.**
  - The attention weight norm grows from 20 at init to about 32 (1e-3), 99 (3e-3) and 342 (1e-2) by step 40k.
  - IWL is delayed accordingly, even though IWL mostly lives in the control parameters.
  - The loss shows no spikes.

## Experiment 2: attention LR × control LR grid

Attention LR {1e-4, 3e-4, 1e-3, 3e-3} × control LR {3e-5, 1e-4, 3e-4, 1e-3} × seeds 0-1. That is 24 new runs; the 8 runs at control LR 3e-4 are reused from Experiment 1. Figures 4-6.

Peak held-out ICL (mean of seeds 0-1):

| Attention LR \ control LR | 3e-5 | 1e-4 | 3e-4 | 1e-3 |
|---|---|---|---|---|
| 3e-3 | 0.54 | 0.52 | 0.63 | 0.69 |
| 1e-3 | 0.95 | 0.94 | 0.88 | 0.52 |
| 3e-4 | 0.94 | 0.91 | 0.64 | 0.51 |
| 1e-4 | 0.89 | 0.74 | 0.52 | 0.51 |

Step at which IWL on training drawings first reaches 0.1, by control LR (attention LR ≤ 1e-3):

| Control LR | Step |
|---|---|
| 3e-5 | about 106k |
| 1e-4 | about 40k |
| 3e-4 | about 12-16k |
| 1e-3 | about 6k |

- **The lower edge of the ICL window depends on the ratio of attention LR to control LR, not on attention LR alone.** ICL appears once the attention LR is about 3x the control LR or more.
  - Attention LR 1e-4 gives no ICL at control 3e-4, but 0.89 at control 3e-5.
- **IWL timing is set by the control LR,** roughly in proportion to 1/control LR. It barely depends on the attention LR, up to 1e-3.
- **This fits a race.** The ICL circuit has to form before IWL solves the task through the control parameters. Otherwise ICL never forms.
- **The upper edge is a separate effect.** At attention LR 3e-3, ICL is weak (0.52-0.69) at every control LR, and IWL is slowed too. This matches the attention-norm blow-up in Experiment 1.

## Caveats and open questions

- 2-3 seeds per cell; no significance tests.
- Final-step metrics come from 625k-step runs. At low control LRs, IWL is still rising at the end.
- **CIWL rises to about 1.0 within about 10k steps at every attention LR,** while IWL on training drawings is still below 0.1.
  - Ranking the right label among 2 seems to need much less in-weights knowledge than recalling it among 7,712.
  - So CIWL is a weak test of memorization in this setup.
- **Next steps:**
  - a two-variable model (an ICL circuit that forms after a plateau, racing an IWL readout whose speed is set by the control LR), fitted to the onset and timing data above;
  - attention-pattern analysis from the checkpoints, to see whether the high-LR failure is attention saturating.

## Evaluation details

### The training task

Each sequence is `[image1, label1, image2, label2, query image]`, and the model predicts the query's label (loss over
all 7,712 labels, query only). Every class has one fixed label.

There are two kinds of sequence, chosen independently with probability 0.5:
- **Bursty:** one context pair is from the query's class, and the other from a different class. ICL, IWL or CIWL can
  solve it.
- **Non-bursty:** both context pairs are from other classes, so only IWL can solve it.

Training uses only the 14 training drawings of each character.

### The evals (5,000 fixed episodes each, re-scored at every eval step)

| Eval | Characters | Drawings | Labels | Scored over | Chance |
|---|---|---|---|---|---|
| `icl_heldout` | the 20 held-out alphabets (never trained on) | any | re-assigned to {0, 1} per episode | the 2 context labels | 0.5 |
| `icl_known` | training characters | held-out drawings | re-assigned to {0, 1} | the 2 context labels | 0.5 |
| `iwl_train` | training characters | training drawings | true labels; both context pairs from other classes | all 7,712 labels | ≈0 |
| `iwl_val` | training characters | held-out drawings | as `iwl_train` | all 7,712 labels | ≈0 |
| `ciwl_val` | training characters | held-out drawings | query class not in context; one context item carries the query's true label | the 2 context labels | 0.5 |
| `flip_val` | training characters | held-out drawings | the two context labels swapped | the 2 context labels | 0.5 |

In every ICL episode, the query is a different drawing from its matching context image.

### Why ICL is scored on the 2 context labels only

The model always scores all 7,712 labels.
- **The restricted score** keeps only the scores of the two labels in context and takes the higher one. See
  `evaluation/singh_metrics.py`, `restricted_accuracy`. Chance is 0.5, so 0.5 means no ICL.
- **The unrestricted top-1** is logged as `full_accuracy`.
- **The two papers we follow score it the same way:**
  - Chan et al. 2022 count only labels 0 and 1.
  - Singh et al. 2025 restrict outputs to the two in-context labels.
- **What the restricted score measures:** whether the model uses the context at all.
- **What the unrestricted score measures:** whether copying from context beats memory.

The two differ a lot. At attention LR 1e-3 (held-out ICL, mean of 3 seeds):

| Step | Restricted (0 vs 1) | Unrestricted top-1 | Known characters: answers the memorized label |
|---|---|---|---|
| 9k (ICL peak) | 0.89 | 0.34 | 0.01 |
| 625k | 0.51 | 0.00 | 0.37 |

At the end, the model's top answer is usually a memorized label, even when that label isn't in context. Labels 0 and 1
are also the real labels of two training classes, which slightly affects the unrestricted score.

### The two LR groups (`optim/singh_groups.py`)

**"Attention LR"** (the "treatment" group):
- the q, k, v, o matrices (64×64) in both attention layers.

**"Control LR"** (everything else):
- `feature_proj`: 512 → 64, maps the frozen ResNet feature into the model;
- `label_embedding`: 7,712 × 64;
- `position_embedding`;
- the LayerNorms (two blocks and the final norm);
- `head`: 64 → 7,712, the output readout.

IWL can be implemented almost entirely in `feature_proj` + `head`, because the residual stream carries the query
image straight to the output. ICL needs the attention matrices to match the query to a context image and copy its
label. It also uses `label_embedding` and `feature_proj`, so the split is not a perfectly clean "ICL knob vs IWL
knob". But each strategy's bottleneck is in a different group.

**Note:** the experiment YAMLs say control LR 1e-5, but the launcher merges `configs/optimizers/adamw.yaml` on top,
so every run used 3e-4 unless a job set `control_lr`. Each run's `config.json` records the actual values.

### Comparison with the standard setups

| | Chan et al. 2022 | Singh et al. 2025 | This study |
|---|---|---|---|
| Image features | trained end-to-end | frozen ImageNet ResNet18 | frozen ImageNet ResNet18 |
| Classes | up to 1,600 (12,800 with augmentation) | 12,800 | 7,712 (964 characters × 8) |
| Context | 8 pairs | 2 pairs | 2 pairs |
| Training mix | mostly 90% bursty; also Zipfian classes | 100% bursty | 50% bursty, uniform classes |
| ICL eval | held-out classes, labels 0/1 | training classes with labels replaced by 0/1 | held-out alphabets, and known characters with new drawings |
| IWL eval | training exemplars | training exemplars | training drawings **and** held-out drawings |

### CIWL is a weak memorization test here

CIWL reaches ~1.0 within ~10k steps at every attention LR, while IWL on training drawings is still below 0.1 (figure
7). Picking the right label out of two takes much less in-weights knowledge than recalling it out of 7,712. CIWL
rises at a rate set by the control LR: 0.8 at about 25k, 9k, 6k and 3k steps for control LR 3e-5, 1e-4, 3e-4 and
1e-3.

## Suggested paper outline

1. **Introduction.** ICL vs IWL competition is known (the race account), but the optimizer settings that decide it
   have not been studied. Question: how does learning rate decide between ICL and IWL?
2. **Setup.**
   - Omniglot paradigm; drawer/alphabet split; 2-layer attention-only model.
   - Two LR groups.
   - Evals and scoring (above).
3. **Result 1: ICL appears only in an LR window, and fades.** Figures 1-3.
4. **Result 2: the lower edge is a ratio.** The attention × control grid, the rescue result, and IWL onset ~1 /
   control LR. Figures 4-6.
5. **Result 3: early dynamics.** ICL is fast or never, and CIWL rises early. Figure 7.
6. **Result 4: the upper edge.** Attention-norm blow-up. Figure 8.
7. **Result 5: measuring IWL.** Training vs held-out drawings, and the CIWL critique.
8. **A minimal race model** (optional, short). `docs/race-model.md`, figure 9. Present it as "consistent with the
   data", not as the explanation. The ratio dependence is partly built in, and the cost term is assumed.
9. **Related work** (`docs/related-work.md`). Position against Gibson, Cui & Reddy 2026 (the same boundary, moved by a
   gradient intervention), Anand et al. 2025 (embedding resets) and Singh et al. 2023 (selective weight decay).
   Address coopetition (Singh 2025): ICL and CIWL also cooperate.
10. **Limitations and future work** (below).

## Limitations

- **Seeds:** 2-3 per setting, and no significance tests. ICL at attention LR 3e-4 varied a lot between seeds.
- **One setting:** one task (Omniglot), one model size (2 layers, width 64), one burstiness (50%), one optimizer
  (AdamW, constant LR).
- **Eval resolution:** evals ran every 3,125 steps. Finer early resolution (up to 40k steps) exists only for
  Experiment 1.
- **IWL still rising:** at low control LRs, IWL is still rising at 625k steps.
- **Upper edge:** the mechanism is inferred from weight norms only. Attention patterns and entropy were not measured.
- **Race model:** the cost term is assumed.

## Next experiments (not run)

Roughly in order of value per cost:
1. **Freeze the control parameters right after ICL forms.**
   - The race model predicts ICL then stops fading.
   - It gives direct causal evidence that control-side IWL removes ICL.
   - A few runs.
2. **Repeat the grid at 100% bursty** (where the competitor is CIWL), **and at 4 layers.** This tests whether the
   ratio boundary is general. The model predicts lower burstiness needs a higher ratio.
3. **More seeds on the boundary cells.**
4. **Attention patterns and entropy from the saved checkpoints:**
   - layer 1: image → own label;
   - layer 2: query → matching item.

   This would show the circuit forming or failing, and tie the upper edge to attention entropy collapse (Zhai et al.
   2023).
5. **Zipfian class frequencies** (Chan et al. 2022), where ICL and IWL coexist. Does the ratio still decide the
   balance?
6. **Analyse the 4-layer SGD LR sweep** already in `results/singh4l/`. It is collected but not analysed.
