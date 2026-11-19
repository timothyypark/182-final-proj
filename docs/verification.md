> **Historical:** this describes the original end-to-end ResNet design, not the setup used for the results. Start with `docs/OVERVIEW.md`.

# Setup verification

Verified in the managed CPU environment using Python 3.12.14, PyTorch 2.9.1+cpu, and uv 0.13.5. This report describes bounded engineering checks, not completed research experiments.

| Check | Result |
|---|---|
| Locked dependency installation and repeatable setup script | Passed |
| Source distribution and wheel build | Passed |
| Separate wheel installation, data-module import, actual-model forward | Passed |
| Original Omniglot archives and processed image checksums | Passed |
| Original images/classes | 32,460 images, 1,623 classes, 20 exemplars each |
| Primary split | 1,055 train / 162 validation / 406 test classes |
| Separate paper-style split | 1,600 train / 0 validation / 23 test classes |
| Fixed validation/test banks | Created for both split configurations |
| Ordinary test suite | **31 passed**, zero failures/errors/skips; 3 slow cases deselected |
| Real-model acceptance suite | **3 passed**, one 1,000-update run per optimizer |
| Exact interrupted/resumed state | Passed for AdamW, SGD, Muon, with dropout and accumulation |
| CPU BF16 | Passed two-update checks for all three optimizers |
| Production batch size 32 | Real AdamW update plus CLI resume to the next update passed |
| Independent checkpoint evaluation | Passed on validation for every acceptance run, plus CLI invocation |
| CSV, PNG and SVG curves | Generated from recorded validation/training metrics |
| Full matrix planning | 18 unique run paths; dry run only |
| Equal-budget tuning planning | 9 unique trial paths; dry run only |
| Ruff lint, format, dependency lock consistency | Passed |

The ordinary suite also checks split disjointness and class completeness, exact bursty counts, exemplar uniqueness, deterministic pairing across optimizers and microbatches, temporary mappings, target exclusion, causal attention at depths 3/6/12, optimizer parameter membership and updates, encoder/Transformer gradients, known-answer metric calculations, evaluation state immutability, test-split gating, tiny real-dataset overfitting, schedule progression, and configuration-mismatch rejection on resume.

Acceptance uses the unmodified 3-layer/64-dimensional model, 105×105 images, batch size 2, 50% burstiness, full 1,055-label output, and 16 validation episodes per evaluation mode. Each optimizer creates step-0, step-100, step-500, and step-1000 checkpoints and validates at steps 500 and 1000. The three checks completed in approximately 289 seconds total on this instance. Their loss/accuracy values establish only that computation and persistence work; they do not establish ICL emergence or optimizer superiority.

## Evidence retained locally

- `reports/verification/unit.xml`: ordinary test results.
- `reports/verification/acceptance.xml`: three long acceptance cases.
- `reports/verification/adamw-cli-evaluation.json`: independent CLI evaluation.
- `reports/verification/curves/`: combined acceptance CSV/PNG/SVG plots.
- `reports/verification/sweep.txt`, `launcher.txt`, `tuning-plan.txt`: planned paths.
- `runs/acceptance/test_1000_steps_real_model_ada0/adamw/`
- `runs/acceptance/test_1000_steps_real_model_sgd0/sgd_momentum/`
- `runs/acceptance/test_1000_steps_real_model_muo0/muon/`

Generated datasets, runs and reports are ignored by Git. The setup script recreates datasets/banks; `scripts/verify.sh` recreates evidence in a fresh acceptance directory. Ordinary tests and slow tests are intentionally separate, so deselected slow tests in the ordinary XML are accounted for by the acceptance XML.

## Deferred work

No 10k pilot, learning-rate tuning trial, 100k main run, final-test evaluation, or long-horizon experiment was launched. This machine has no GPU; CUDA/FP16 and GPU runtime reproducibility remain unverified. The 1600-class split's held-out validation protocol, tuned learning rates, pilot architecture selection, and final run horizon remain research decisions. The provided configuration is a reference-inspired implementation, not a numerical reproduction of the original JAX experiment.

The environment draft contains the tested install script and startup instructions. Publication is a separate environment-settings action; a fresh published task has not been verified. Source files, tests, configuration, documentation, and the dependency lockfile are included in the review branch; generated data and run artifacts remain local.
