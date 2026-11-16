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
| Exact spec extraction from Singh et al. | In progress |
| Frozen-encoder embeddings, 2-pair sequences, attention-only model, evaluators, long-run checkpointing | Not started; begins once the spec is confirmed |
| LR sweep, seed runs, plots | Not started |

## Open items

- Confirm from the paper: exact transforms for the 8× augmentation and use of the 184 non-training classes;
  ResNet18 layer/normalisation for grayscale input; label vocabulary and token layout; how the second context
  class is chosen; exact ICL/IWL/CIWL/Flip construction and accuracy definition; warmup/schedule, weight decay,
  gradient clipping, and total training length.
- How 50% bursty is defined with 2 context pairs (non-bursty = query class absent from both pairs).
- Which codebase hosts this run (`gpu_sweep/` vs `src/icl_dynamics/`); augmentation is currently being added to
  `src/icl_dynamics`.
- Final LR grids after the pilot timing/stability run.
