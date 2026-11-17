# Results

All numbers are 2-way accuracy on fixed evaluation sets (chance = 0.5 for ICL and override).
Optimizer under test is applied to the Transformer weight matrices only; everything else uses Adam 3e-4.
Batch 32, 4k-step linear warmup, then constant LR. Figures are in `figs/`, raw logs in `run_logs/`.

## 1. Learning-rate sweep, 100k steps (3 seeds per stable LR)

`figs/lr_grid_pb1.0.png`, `figs/lr_grid_pb0.5.png`, tables `figs/lr_grid_pb*.md`.

100% bursty training, mean of 3 seeds:

| optimizer | best LR | ICL (held-out) | follows swapped context | IWL |
|---|---|---|---|---|
| Muon | 3e-3 | 0.98 | 0.96 | 0.01 |
| SGD+momentum | 1e-2 | 0.96 | 0.91 | 0.01 |
| AdamW | 3e-4 | 0.96 | 0.88 | 0.02 |

- Every optimizer has a band of learning rates (about one decade wide) where the model ends up in-context.
  Below or above it the model leans on memorised labels instead.
- Muon at 1e-2 shows ICL emerging and then collapsing within 100k steps (peak 0.86, then about 0.55).
- The lowest-training-loss LR is usually on the low edge of the band and is less in-context,
  so choosing the LR by training loss biases toward memorisation.

50% bursty training: every stable run memorises (IWL 0.93 to 0.99, follows swapped context 0.00).
Only AdamW at 1e-3 also develops some ICL (0.68).

## 2. Long training, out to 1M steps

`figs/long_pb1.0.png`, `figs/long_pb0.5.png`, table `figs/long_summary.md`.

Following swapped context labels (100% bursty, best LR, mean of 3 seeds):

| optimizer | 100k | 250k | 500k | 750k | 1M |
|---|---|---|---|---|---|
| Muon 3e-3 | 0.96 | 0.94 | 0.85 | 0.77 | 0.68 |
| SGD 1e-2 | 0.91 | 0.89 | 0.85 | 0.76 | 0.66 |
| AdamW 3e-4 | 0.88 | 0.87 | 0.80 | 0.69 | 0.65 |

- ICL on held-out classes stays at 0.95 to 0.97 for all three to 1M steps.
- On familiar classes, all three slowly shift from trusting the context to trusting their weights
  (transience, as in Singh et al. 2023). IWL rises to 0.08 (Muon), 0.14 (SGD), 0.24 (AdamW).
- Muon holds onto context longest and memorises least; by 1M steps the three are close on override.
- AdamW at 1e-3 is the strongest transience case: following context drops from 0.86 (10k) to 0.01 (1M)
  and held-out ICL falls from 0.92 to 0.72.

## Run inventory

| group | what | runs |
|---|---|---|
| `pilot` | first 10k-100k checks (three were stopped early on purpose) | 4 |
| `sweep` | 50% bursty LR sweep, seed 0, 100k | 18 |
| `sweep_pb1.0` | 100% bursty LR sweep, seed 0, 100k | 18 |
| `final_pb0.5`, `final_pb1.0` | seeds 1 and 2 across the LR grid, 100k | 52 |
| `long` | continuations to 1M steps | 13 |

Checkpoints (24 GB) are not in git. They are on tiamat at `/data/maitree-tiamat/icl-optimizers/runs/`.
