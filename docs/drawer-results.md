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
