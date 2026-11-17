# Singh-style optimizer study: results log

Design, LR-selection rules and pre-registered measures: `docs/singh-style-run.md`. How to run: `docs/singh-runbook.md`.

## Setup

- **Data and model:** 8× augmented Omniglot, frozen ResNet18 features, 2 context pairs, attention-only transformer of width 64.
- **Optimizers:** the compared optimizer acts only on the attention q/k/v/o matrices; all other parameters use a shared Adam control.
- **Training:** constant LR, 625k steps (20M sequences), batch 32.
- **Evaluation:** every 3,125 steps on 5,000 episodes each of `icl_singh`, `icl_heldout`, `iwl`, `ciwl` and `flip`. ICL, CIWL and Flip are scored over the context labels only (chance 0.5). IWL is scored over all labels (chance ≈0).
- **Hardware:** GCE g2-standard-96 (8× L4), `icl-l4x8`, asia-northeast3-b.
- **Checkpoints:** about 10 per decade, steps 0–625k, plus `latest`, including model and optimizer state. They are stored only on the VM disk, which persists while the VM is stopped (about 52 GB for the 2-layer runs). They are not on the Mac or in GCS.

## Experiment 1: 2 layers (53 runs, completed 2026-11-17)

**Design:** for each optimizer and burstiness, 3 LR roles (peak-ICL, middle, memorization end) × seeds 0–2, plus AdamW 3e-3 on seed 100 as a check.

**Data:** `results/singh_aug8/`:
- `runs/`: metric logs for 101 runs (53 final runs plus the sweep);
- `logs/`;
- `summary_measures.txt`;
- `figs/`.

**AdamW 3e-3 check:** peak ICL was 0.78 at 100% bursty and 0.67 at 50% bursty, versus 0.96 and 0.93 at 1e-3, so 1e-3 stays as AdamW's peak-ICL LR.

**100% bursty, peak-ICL LR** (mean [min–max] over seeds 0–2):

| | Peak ICL | Final ICL | ICL area | Half-life (steps) | CIWL ≥ 0.9 at step |
|---|---|---|---|---|---|
| AdamW 1e-3 | 0.963 [.956–.970] | 0.622 [.553–.673] | 0.763 | 126k | 113k |
| Muon 1e-3 | 0.972 [.971–.974] | 0.531 [.522–.545] | 0.758 | 146k | 114k |
| SGD 1e-2 | 0.946 [.913–.963] | 0.619 [.531–.694] | 0.690 | 122k | 86k |

**50% bursty, peak-ICL LR:**

| | Peak ICL | Final ICL | Final IWL | ICL area |
|---|---|---|---|---|
| AdamW 1e-3 | 0.926 [.918–.941] | 0.500 | 0.795 | 0.400 |
| Muon 3e-3 | 0.941 [.916–.954] | 0.509 | 0.719 | 0.533 |
| SGD 1e-2 | 0.692 [.508–.934] | 0.506 | 0.790 | 0.173 |

**Findings:**
- **All runs reproduce Singh's result.** ICL peaks early (6k–40k steps) and then fades.
  - At 100% bursty, CIWL takes over (ends ≈1.0), Flip goes to 0, and IWL stays ≈0.
  - At 50% bursty, ICL returns to chance and IWL climbs to ≈0.8.
- **All three optimizers learn ICL about equally well and equally fast.** They differ afterwards.
  - At 100% bursty, Muon's ICL fades the most completely: about 0.53 on all 3 seeds.
  - AdamW and SGD usually keep about 0.65, but 1 seed each also fades to about 0.55. With 3 seeds, the separation is suggestive, not conclusive.
  - The same direction holds at the middle LR: Muon 3e-4 ends at 0.56, AdamW 1e-4 at 0.68.
- **At 50% bursty, Muon holds ICL the longest** (largest ICL area) and ends with the lowest IWL. This is confounded by its LR: 3e-3, versus 1e-3 at 100% bursty.
- **SGD is unreliable from seed to seed.** At 50% bursty, 1e-2 peaked anywhere from 0.51 to 0.93. At 100% bursty, 3e-3 peaked anywhere from 0.53 to 0.96.
- **At memorization-end (low) LRs, ICL never appears for any optimizer.** The model goes straight to CIWL or IWL.
- **LR window, from the seed-100 sweep at 100% bursty** (the LR range where peak ICL exceeds 0.9):

  | Optimizer | Range | Width |
  |---|---|---|
  | Muon | 3e-4 to 1e-2 | about 1.5 decades |
  | AdamW | 3e-4 to 1e-3 | about 0.5 decades |
  | SGD | 1e-2 only | a single grid point |

  These are single-seed results.
- **A higher LR makes ICL peak earlier and fade faster.** For AdamW at 100% bursty:

  | AdamW LR | 1e-4 | 3e-4 | 1e-3 | 3e-3 |
  |---|---|---|---|---|
  | Peak step | 98k | 28k | 26k | 22k |
  | Half-life (steps) | 171k | 144k | 126k | 12.5k |

## Experiment 2: 4 layers (18 runs, completed 2026-11-17)

**Design:** the same setup with `layers: 4`, at the 2-layer peak-ICL LRs (no new sweep), seeds 0–2.
- Configs: `configs/experiments/singh4l_bursty{100,50}.yaml`
- Job list: `configs/singh4l_jobs.json`

**Data:** `results/singh4l/`:
- `runs/`;
- `l4.log`;
- `summary_measures.txt`;
- `figs/`, including `2_depth_comparison.png`, which compares 2-layer and 4-layer runs.

| | 100% bursty: peak ICL | 100% bursty: final ICL | 50% bursty: peak ICL | 50% bursty: final IWL |
|---|---|---|---|---|
| AdamW 1e-3 | 0.966 [.961–.973] | 0.621 [.609–.639] | 0.911 [.864–.938] | 0.803 |
| Muon (1e-3 / 3e-3) | 0.974 [.971–.978] | 0.566 [.527–.620] | 0.945 [.935–.951] | 0.734 |
| SGD 1e-2 | 0.562 [.504–.602] | 0.509 | 0.645 [.508–.917] | 0.830 |

**Findings:**
- **AdamW and Muon behave almost identically at 2 and 4 layers.** Peak, timing and CIWL takeover all match. The qualitative picture is robust to depth.
- **At 100% bursty, Muon still ends lowest** (0.57 vs 0.62), but the seed ranges now overlap. The direction is consistent across both depths; the separation is weaker than at 2 layers.
- **At 50% bursty, the 2-layer pattern repeats.** Muon holds ICL slightly longer and ends with the least IWL.
- **SGD at 1e-2 fails at 4 layers.** ICL barely appears at 100% bursty, where CIWL reaches about 1.0 by 10k steps. At 50% bursty only 1 of 3 seeds develops ICL.
  - This is most likely an LR-transfer problem: SGD's best LR shifts with depth, while the adaptive and normalized optimizers carry over.
  - It is not a fair 4-layer SGD comparison until SGD gets its own LR check.

## Literature checks (2026-11-17, from web-search summaries, not full reads)

- **Muon vs SGD seed variance:** no direct study found. A few small studies report lower seed variance for Muon than for Adam (e.g. arXiv 2509.26030, 2606.04662).
  - Crawshaw et al. (ICML 2026) report that plain Muon is sensitive to LR.
- **Optimizer effects on ICL vs IWL:** no direct study found.
  - The closest is arXiv 2505.17863: SGD substantially slows sparse-attention emergence compared with Adam.
- **Seed effects in Singh et al. 2025:** the data seed barely matters. The initialization seed can shift when ICL fades, but not the overall shape. Our seeds vary both together.
- **Optimizer switching mid-training:** studied for LLM pretraining loss (e.g. arXiv 2610.22650, 2606.21514), not for ICL. We considered a swap experiment and decided against it.

## How the ICL test works, and why it floors at 0.50

**How the test is built** (`data/singh_eval_banks.py`, `evaluation/singh_metrics.py`):
- **A fixed bank:** 5,000 `icl_singh` episodes are generated once from a fixed seed and saved. Every run is scored on the same episodes at every evaluation, so curve wiggles reflect model changes, not resampling.
- **Each episode:** two different training characters, with the query matching one of them. Their real labels are replaced by a random assignment of {0, 1}, so memorized labels carry no information.
- **Scoring:** `restricted_accuracy` takes the argmax over the logits of the two context labels only, so chance is 0.5.

**Why it floors at 0.50.** Once context-matching is gone, the model's preference between the two labels is unrelated to the correct one: labels and match position are both random. Scoring below 0.5 would need something that systematically points to the wrong label.
- Flip has such a signal: the memorized label is planted on the wrong context item. That's why Flip drops to 0 while ICL stops at 0.5.

**It does go below 0.5 by chance.** For 50% bursty runs after step 400k (n = 3,285 evaluations):

| Mean | Min | Max | Share below 0.5 |
|---|---|---|---|
| 0.505 | 0.484 | 0.646 | 38% |

This matches the binomial SD for 5,000 coin flips, ≈ 0.007 (2-SD range ≈ 0.486–0.514). Because the bank is fixed, a model with no ICL can sit slightly above or below 0.5 for a stretch.

## Caveats

- Final runs have 3 seeds each; differences are described, not significance-tested.
- The LR-role selection rule was changed after seeing sweep results; this is documented in `singh-style-run.md`.
- Muon's peak-ICL LR differs between mixtures (1e-3 vs 3e-3).
- The SGD 100% bursty grid has no middle LR, because its two other roles are adjacent on the grid.
- Metrics were logged every 3,125 steps, which is coarse for the 50% bursty peaks (around 10k steps). The checkpoints allow finer re-evaluation.

## Open next steps

1. **In progress (launched 2026-11-17): 4-layer SGD LR sweep.** Job list: `configs/singh4l_sgd_lr_jobs.json`.
   - **Grid:** 1e-3, 3e-3, 3e-2, 1e-1, 3e-1 (1e-2 already done), both mixtures, seeds 0–2, so 30 runs.
   - **Why seeds 0–2 rather than the seed-100 sweep protocol:** SGD is unreliable from seed to seed, so a single seed could pick the wrong LR. With seeds 0–2, the sweep runs double as the final runs.
   - **Selection rule** (fixed before results): for each mixture, the highest mean (over seeds 0–2) peak `icl_singh`; ties within 0.005 go to the lower LR.
2. More seeds at the peak-ICL LR, 100% bursty, to settle whether Muon's ICL fades more.
3. Free analyses on existing data:
   - peak ICL, final ICL and final IWL vs LR, per optimizer;
   - whether curves at different LRs line up when plotted against LR × steps.
4. Muon at 1e-3 at 50% bursty (seeds 0–2), to remove the LR confound.
5. Back up the checkpoints. This needs a bucket the VM can write to; the VM's storage access is currently read-only.
