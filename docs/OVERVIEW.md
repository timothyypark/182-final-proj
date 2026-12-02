# Start here: project overview

This is the entry point for anyone picking up the project. It explains:
- what we studied;
- what we found;
- why each choice was made;
- which docs are current.

## Research question

Why does the learning rate change whether a transformer learns in context (ICL) or in its weights (IWL)?

- **ICL:** the model reads the answer from the example pairs in its context.
- **IWL:** the model memorizes a class → label mapping in its weights.
- **Setting:** the standard Omniglot few-shot paradigm (Chan et al. 2022; Singh et al. 2023, 2025).
- **Model:** a 2-layer attention-only transformer.

## Main findings

1. **ICL only appears in a window of learning rates, and it always fades.** With one LR on the attention matrices and
   the rest of the model fixed at 3e-4:
   - ICL appears around attention LR 1e-3 (peak 0.89 on held-out alphabets);
   - it is weak at 3e-4 and 3e-3;
   - it is absent at 3e-5, 1e-4 and 1e-2.
2. **The lower edge of the window depends on a ratio of two LRs, not on one LR.**
   - The two LRs: the attention LR (q/k/v/o matrices), and the "control" LR on everything else (image projection,
     label embedding, output head, norms).
   - ICL appears once the attention LR is about 3× the control LR or more.
   - Lowering only the control LR brings ICL back at an attention LR where it never appeared (1e-4: 0.51 → 0.89).
3. **IWL timing is set by the control LR.** IWL onset scales roughly with 1 / control LR and barely depends on the
   attention LR. Together with finding 2, this supports a race: the ICL circuit has to form before IWL solves the
   task, or it never forms.
4. **The upper edge is a separate effect.** At high attention LR:
   - the attention weights blow up (norm 20 → 99 at 3e-3, → 342 at 1e-2, by step 40k);
   - both ICL and IWL slow down;
   - the loss shows no spikes.
5. **Most measured IWL is memorization of specific images.**
   - IWL on new drawings of trained characters plateaus at ~0.36, while IWL on the training drawings reaches ~0.93.
   - Earlier Omniglot work measures IWL on training images, which hides this.
   - The CIWL eval (Singh 2025) saturates at ~1.0 while real IWL is still below 0.1, so it is a weak test of
     memorization.

## What's new and what isn't

See `docs/related-work.md`.

- **Already known:** the "race between ICL and IWL" idea (Reddy 2024; Nguyen & Reddy 2025; Singh et al. 2025).
- **New, as far as we found:**
  - per-parameter-group LRs as the knob that decides the race;
  - the ~3× ratio threshold and the rescue result;
  - "ICL onset doesn't scale with 1/LR";
  - the effect of attention-norm blow-up on ICL;
  - the gap between IWL on training drawings and on held-out drawings.
- **The closest paper:** Gibson, Cui & Reddy 2026. They move the same boundary with a gradient-reweighting
  intervention in a Markov-chain task.

## How the project got here

1. **Original plan:** compare optimizers (AdamW, SGD+momentum, Muon) on ICL vs IWL, with an end-to-end ResNet
   encoder. See `docs/implementation-plan.md` and `docs/methodology.md`. This was superseded before the main runs.
2. **Optimizer study, Singh-style setup** (frozen ResNet18 features, 2 context pairs; `docs/singh-style-run.md`,
   `docs/singh-results.md`).
   - The compared optimizer acts only on the attention matrices; everything else uses a fixed Adam at LR 3e-4.
   - At 2 and 4 layers, 100% and 50% bursty, all optimizers reproduced Singh's result: ICL appears, then fades.
   - Optimizer differences were small and inconsistent across seeds.
   - The clearest effect was the learning rate itself.
   - The 4-layer SGD LR sweep (30 runs: 24 finished, 6 diverged) is in `results/singh4l/` but has not been analysed.
3. **Pivot to the LR question.** We asked why LR changes ICL vs IWL. We dropped the optimizer comparison and used
   AdamW only, with a denser LR grid.
4. **New data split and evals** (`docs/drawer-results.md`, Setup). The old evals had two problems:
   - IWL was measured on the training images, so it couldn't separate "learned the character" from "memorized these
     20 drawings".
   - Held-out ICL characters shared alphabets with training characters.

   So we split each training character's 20 drawings 14 / 6 (train / held out), and test ICL on 20 alphabets never
   seen in training. We dropped separate val/test sets because we only compare learning curves across LRs and never
   pick a "best" model.
5. **Experiment 1: attention-LR sweep at 50% bursty** (18 runs). This found the ICL window and the
   memorization gap.
   - Why 50% bursty: it is the regime where ICL and IWL directly compete. At 100% bursty, pure IWL is never needed,
     and the competitor is CIWL instead.
6. **Analysis of Experiment 1.**
   - ICL onset was "fast or never", not 1/LR.
   - IWL timing barely moved with the attention LR. This suggested IWL lives mainly in the control parameters,
     which had a fixed LR.
   - Hypothesis: a race between an attention-side ICL circuit and control-side IWL.
7. **Experiment 2: attention LR × control LR grid** (24 new runs plus 8 reused). This was the deciding test. If the
   race is real, the boundary should follow the ratio of the two LRs. It did.
8. **Race model** (`docs/race-model.md`). A 5-parameter model reproduces the ratio boundary, "fast or never" and the
   fading. We judged it a modest addition: the ratio-dependence is partly built in, and its key cost term is
   assumed. It is best presented as a short section or appendix.
9. **Weights shared on Hugging Face:** https://huggingface.co/Bnobvey/icl-lr-race-omniglot (the 32 grid models, 40
   checkpoints each).

## Which docs are current

| Doc | Status |
|---|---|
| `docs/OVERVIEW.md` (this file) | Current; start here |
| `docs/drawer-results.md` | **Current.** Main results for the LR study, evaluation details, paper outline, next steps |
| `docs/related-work.md` | **Current.** Literature check and novelty verdicts |
| `docs/race-model.md` | Current. The minimal race model |
| `docs/singh-runbook.md` | Current. How to run jobs on the GPU VM (use the drawer configs for the LR study) |
| `docs/singh-results.md` | Current for the earlier optimizer study; background for the paper |
| `docs/singh-style-run.md` | Design of the earlier optimizer study. Its LR-selection rules don't apply to the LR study |
| `docs/hf_model_card.md` | The README of the Hugging Face weights repo |
| `docs/implementation-plan.md`, `docs/methodology.md`, `docs/verification.md` | **Historical.** The original end-to-end ResNet design, not what the results use |

## Where things are

- **Results:** `results/drawer50/runs/` (42 runs: metrics, step-0 evals, fine checkpoint evals) and
  `results/drawer50/figs/` (figures 1-9). Earlier studies: `results/singh_aug8/` and `results/singh4l/`.
- **Configs:**
  - `configs/datasets/omniglot_drawer_alpha_aug8.yaml`
  - `configs/experiments/drawer_bursty50.yaml`
  - `configs/drawer50_adamw_jobs.json` (Experiment 1)
  - `configs/drawer50_lr2d_jobs.json` (Experiment 2)
- **Code:**
  - `src/icl_dynamics/data/splits.py`, `omniglot.py`: the drawer/alphabet split.
  - `data/singh_sampler.py`: training sequences.
  - `data/singh_eval_banks.py`: eval episodes.
  - `evaluation/singh_metrics.py`: scoring.
  - `optim/singh_groups.py`: the two LR groups.
  - `singh_launcher.py`: job launching.
- **Scripts:**
  - `scripts/plot_drawer50.py`, `plot_lr2d.py`: figures.
  - `scripts/eval_step0.py`, `eval_checkpoints.py`: checkpoint evals.
  - `scripts/race_model.py`: the race model.
  - `scripts/export_weights.py`: the Hugging Face export.
- **Weights:** Hugging Face (above). Full checkpoints with optimizer state exist only on the GCP VM `icl-l4x8`
  (project `agrosbio`, zone `asia-northeast3-b`), under `~/182-final-proj/runs/`.

## Reproducing the results

See **[../REPRODUCE.md](../REPRODUCE.md)** for setup, training commands, circuit analysis, and
a mapping from every paper figure and table to the script that generates it.

## Practical notes

- **VM availability:** the 8×L4 VM often can't start because GPUs in the zone run out ("STOCKOUT"). Retrying every few
  minutes eventually works. A G2 machine can't be switched to a CPU-only type.
- **On the VM:**
  - Always use `uv run --no-sync`, because a plain `uv run` reinstalls CPU-only torch.
  - `uv` lives in `~/.local/bin`, which isn't on the PATH in non-interactive SSH.
- **Reproducibility:** GPU training isn't bit-for-bit deterministic, so reruns are close but not identical. Use the
  Hugging Face weights to inspect the exact models.
