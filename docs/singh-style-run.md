# Singh-style run: augmented Omniglot, optimizer comparison

Status: **planned** (design document; no results yet). Last updated 2026-11-16.

## Why a new run

The first round of experiments (`gpu_sweep/` on `maitree/gpu-sweep`) trained a jointly learned ResNet + 3-layer Transformer
on 1,623 Omniglot classes with 8 context pairs for 100k steps. Preliminary findings:

- The data mix decides *whether* ICL emerges: always at 100% bursty, essentially never at 50% bursty
  (one single-seed exception: AdamW lr 1e-3).
- Within 100% bursty, the learning rate moves final ICL from chance (0.5) to ~0.98; at their best LRs the three
  optimizers end within ~2 points of each other. A possible Muon effect on context-following is not yet established.
- Transient ICL (rise then fade) appeared only at too-high LRs (e.g. Muon 1e-2), on single seeds.

100k steps (~3.2M sequences) ends roughly where ICL *transience* begins in Singh et al. (2025), whose ICL rises and
fades between ~3M and ~20M sequences. This run moves to their setup so we can study emergence **and** transience,
and how the optimizer changes them, with a direct comparison to published results.

Reference: Singh et al., "Strategy Coopetition Explains the Emergence and Transience of In-Context Learning",
ICML 2025, [arXiv:2503.05631](https://arxiv.org/abs/2503.05631).

## Design: changes relative to the first run

| # | Change | First run (`gpu_sweep`) | This run | Why |
|---|---|---|---|---|
| 1 | Class augmentation | 1,623 classes | 1,623 × 8 (rotations × flips) = 12,984 classes, each augmented version a distinct class; 12,800 train | Matches Singh; far more classes to memorise shifts the ICL/IWL balance |
| 2 | Image encoder | ResNet trained jointly from scratch | Frozen ImageNet-pretrained ResNet18; embeddings precomputed once | Matches Singh; makes training ~10× cheaper so long runs are feasible |
| 3 | Training length | 100k steps (~3.2M sequences) | ~20M+ sequences (~600k+ steps at batch 32) | Transience in Singh happens between ~3M and ~20M sequences |
| 4 | Context length | 8 exemplar-label pairs + query (17 tokens) | 2 exemplar-label pairs + query | Singh's evaluators (CIWL, Flip) and the ICL/CIWL competition are defined for 2 pairs |
| 5 | Model | 3-layer pre-LN Transformer with MLPs, width 64, 8 heads | 2-layer attention-only Transformer, width 64, 8 heads, learned absolute positions | Matches Singh; their mechanistic account depends on it |
| 6 | Evaluations | ICL, IWL, context override | ICL, IWL, **CIWL**, Flip (Singh definitions) | CIWL is the strategy that replaces ICL in Singh; Flip ≈ our override test |
| 7 | LR grid | AdamW from 3e-5 | Extend AdamW down to 1e-5 | Singh used Adam at lr 1e-5 |

### Deliberate differences from Singh et al.

- **Optimizers.** AdamW, SGD+momentum and Muon (Singh used Adam only). As before, the compared optimizer acts on
  the Transformer weight matrices; all other parameters use a fixed control optimizer.
- **Burstiness.** Two conditions, **50% and 100% bursty** (Singh trains 100% bursty only). 50% bursty is our extension.

## Evaluations

Defined as in Singh et al. (exact construction to be confirmed from the paper; see Open items):

- **ICL**: labels in context are remapped so stored label mappings are useless; the model must use the context.
- **IWL**: the query's class and label are absent from the context; only memorised knowledge helps.
- **CIWL** (context-constrained in-weights learning): the correct label is present in context but attached to the
  wrong exemplar. Solvable by "I memorised this class is label A, and A is in the context".
- **Flip**: context labels swapped relative to training. 1.0 = pure ICL, 0.0 = pure CIWL.

Plotted Singh-style: ICL, IWL and CIWL accuracy against training sequences on shared axes, one panel per
optimizer × burstiness, mean over 3 seeds with min–max band.

## Protocol

1. **LR sweep** per optimizer × {50%, 100%} bursty, seed 0. Provisional grids (to be revised after a short pilot):
   AdamW {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}, SGD+momentum {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}, Muon {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}.
2. **LR selection rule** fixed before looking at results. Default: lowest mean training loss over the final window
   (does not look at ICL/IWL, as in the first run). If the winner sits at a grid edge, extend the grid before selecting.
3. **Seed runs**: seeds 1 and 2 at each selected LR (3 seeds per optimizer × burstiness). Training seeds are
   independent of evaluation-set seeds.
4. **Checkpoints** log-spaced over training (dense early, sparse late) plus resumable `last` state, so
   transience can be analysed from weights without filling the disk.

## Compute estimate (unverified)

With frozen precomputed embeddings and a 2-layer attention-only model, a step should cost a few milliseconds,
dominated by kernel-launch overhead. Rough guess: 30–60 min per 600k-step run, several runs in parallel on one A100
80GB. To be replaced by a measured timing run before launching the sweep.

## Ownership and status

| Piece | Status |
|---|---|
| 8× class augmentation | In progress (separate workstream) |
| Exact spec extraction from Singh et al. | Done (see Reference spec) |
| Frozen-encoder embeddings, 2-pair sequences, attention-only model, evaluators, long-run checkpointing | Implemented (`icl_dynamics`, `style: singh`) |
| LR sweep, seed runs, plots | Not started |

## Reference spec (Singh et al. paper + released code)

Source: paper ([arXiv v2](https://arxiv.org/html/2503.05631v2)) and the authors' code,
[github.com/aadityasingh/icl-dynamics](https://github.com/aadityasingh/icl-dynamics) (commit 85b895c,
`coopetition_paper_sweep.py`). In that code "iters" counts **sequences**, not steps.

- **Augmentation:** rotations {0, 90, 180, 270}° × {no flip, horizontal flip} = 8. Chan et al. (2022) treat each
  (character, transform) as its own class of 20 exemplars. The train split is deterministic, not random:
  train = 1600 characters × 8 transforms = 12,800 classes; the remaining 23 characters × 8 = 184 classes are unused
  by the main-run evaluators. Caveat: as read (not run), the released feature-extraction indexing groups 20 consecutive
  (image, transform) items per class rather than clean (character, transform) classes.
- **Encoder:** torchvision `ResNet18_Weights.IMAGENET1K_V1`, frozen, features extracted once offline.
  Preprocessing: Resize(224) → CenterCrop(224) → Grayscale(3 channels) → ToTensor → ImageNet Normalize.
  The 512-d avgpool feature is projected with Linear(512→64, bias). No embedding noise.
- **Labels and tokens:** output vocabulary 12,800 (label of class c is c). Labels are embedded with
  Linear(12800→64, no bias), init truncated normal std 0.02. Tokens are interleaved `[x1, l1, x2, l2, xq]`
  (length 5).
- **Sequences:** query class uniform over the 12,800 (no Zipf). Bursty: one context item from the query class and
  one distractor from a uniformly random other class, order shuffled. Exemplars are drawn uniformly with replacement
  from the 20, so the context exemplar equals the query image with probability 1/20.
- **Model:** learned absolute positions, a Linear(32→64, no bias) on one-hot position. 2 pre-LN attention-only blocks
  (`x + Attn(LN(x))`). Attention: qkv Linear(64→192, no bias), output Linear(64→64, no bias), 8 heads × dim 8,
  causal. Then final LN and unembedding Linear(64→12800, bias). Loss: cross-entropy on the query only.
  Init: lecun_normal (truncated, variance 1/fan_in), zero biases, LN affine with eps 1e-5.
- **Optimization:** Adam β = (0.9, 0.999), eps 1e-8, lr 1e-5, batch 32, constant LR. No warmup, schedule,
  clipping or weight decay.
- **Length and seeds:** most plots use 20M sequences (625k steps); the main sweep runs 64M (2M steps).
  The main run uses init seed 5 and train seed 2; the appendix adds 2 more init/train seeds.
- **Evaluators:** all four use **training classes** (the first 1600) and exemplars 0–4, with 5,000 fixed sequences
  each, evaluated every 100k sequences.
  - ICL: bursty sequence, class labels replaced by a random permutation of {0, 1}.
  - IWL: both context classes differ from the query class; labels unchanged.
  - CIWL: as IWL, but one random context item carries the query's true label.
  - Flip: bursty sequence with the two context labels swapped.
  - Accuracy: ICL, CIWL and Flip use argmax restricted to the labels in context (chance 0.5); IWL uses
    full-vocabulary argmax.
- **Sensitivities reported:**
  - Learned absolute positions are required (sinusoidal and RoPE gave no ICL).
  - Fewer classes weakens transience.
  - MLPs give transience followed by resurgence.
  - Forcing the context exemplar to be the query image makes ICL persist.

## Decisions (final, 2026-11-16)

1. **Augmentation:** clean (character × transform) classes on the existing 1055/162/406 base split
   (`omniglot_65_10_25_aug8`): 8,440 train / 1,296 val / 3,248 test virtual classes, distinct base characters within
   an episode. Deviations from Singh: fewer training classes (8,440 vs 12,800) in exchange for held-out classes.
2. **Codebase:** implemented inside `icl_dynamics` (`style: singh` configs); the first-run `gpu_sweep` code is untouched.
3. **Training length:** 20M sequences (625k steps) for every run; runs can be extended later with `singh-resume`
   (constant LR makes extension exact; checkpoint steps are absolute and log-spaced).
4. **ICL evaluators:** both Singh's (`icl_singh`, training classes relabelled {0, 1}) and held-out (`icl_heldout`).
5. **Optimizer scope (option A):** the compared optimizer acts only on the 8 attention q/k/v/o matrices (q, k, v as
   separate matrices); everything else uses control Adam lr 3e-4 (the experiment YAMLs say 1e-5, but the launcher merges `configs/optimizers/*.yaml` on top, so every run used 3e-4).
6. **LR selection:** lowest mean training loss over the final 10k steps, non-diverged runs only, chosen per
   (optimizer, burstiness); grid extended if the winner is at an edge.
7. **Burstiness:** 50% and 100% now; 90% possibly later. Non-bursty = both context classes differ from the query class.
8. **Checkpoints:** log-spaced (absolute steps) plus a resumable `latest`.
9. **Seeds:** sweep on seed 100; final runs are seeds 0, 1, 2 at the locked LR for each (optimizer, burstiness).
10. **Hardware:** GCP `g2-standard-96` (8× L4), ~6 jobs per GPU. See `docs/singh-runbook.md`.

## Revision after the LR sweep (2026-11-16, before any final-seed results)

**What the sweep showed (seed 100, 625k steps, 6 LRs per optimizer):** the loss rule (decision 6) selects low LRs at
which ICL never emerges (selected LRs had peak `icl_singh` 0.51–0.53). The model goes directly to CIWL, so final runs
at those LRs would show flat chance-level ICL for every optimizer. Four of six loss-selected LRs were also at the low
edge of the grid; a downward extension was started and then stopped when this rule was replaced. This change of rule
was made **after** seeing sweep results and is reported as such.

**Replacement design: three LR roles per (optimizer, burstiness), chosen from the seed-100 sweep.**

- *Peak-ICL LR*: highest peak `icl_singh` restricted accuracy. Ties within 0.005 go to the lower LR.
- *Memorisation end*: lowest final-window training loss (the original rule; equals the best-IWL LR at 50% bursty).
- *Middle*: the grid LR closest to the log-midpoint of the two. Omitted when they are adjacent.

| | Peak-ICL | Middle | Memorisation end |
|---|---|---|---|
| AdamW 100% | 1e-3 | 1e-4 | 3e-5 |
| Muon 100% | 1e-3 | 3e-4 | 1e-4 |
| SGD 100% | 1e-2 | — | 3e-3 |
| AdamW 50% | 1e-3 | 1e-4 | 3e-6 |
| Muon 50% | 3e-3 | 3e-4 | 1e-4 |
| SGD 50% | 1e-2 | 3e-3 | 1e-3 |

Final runs: seeds 0, 1, 2 for each of these 17 settings (51 runs, 625k steps), listed in
`configs/singh_final_jobs.json`. AdamW's peak-ICL LR is at the top of its grid, so AdamW 3e-3 (seed 100, both
burstiness values) is added as a sweep check. If it peaks higher by more than 0.005, AdamW's peak-ICL role moves to 3e-3
and that LR gets seeds 0–2.

**Comparison measures, fixed before final results.** Primary comparison is across optimizers at the *peak-ICL* role
(not at equal numeric LR, which means different step sizes across optimizers). The other two roles are robustness and
descriptive context. Per run, from `validation.jsonl` (evaluated every 3,125 steps), refined early by post-hoc
evaluation of the log-spaced checkpoints:

1. Peak `icl_singh` (restricted accuracy) and the step at which it occurs.
2. Final `icl_singh` and `icl_heldout` (at 625k steps).
3. ICL half-life: steps from the peak until `icl_singh` first falls below `0.5 + (peak − 0.5)/2`; censored if never.
4. CIWL takeover: first step at which `ciwl` restricted accuracy ≥ 0.9.
5. Final `flip` restricted accuracy (1 = ICL, 0 = CIWL) and final `iwl` full accuracy.
6. Area under the `icl_singh − 0.5` curve over training (log-step axis), a single summary of ICL persistence.

Reported as mean and min–max over seeds 0–2. With three seeds, differences are described, not significance-tested.

## Open items

- Equinox and PyTorch use different LayerNorm and init conventions; these need to be matched explicitly.
- Which codebase hosts this run (`gpu_sweep/` vs `src/icl_dynamics/`); augmentation is currently being added to
  `src/icl_dynamics`.
- Final LR grids after the pilot timing/stability run.
