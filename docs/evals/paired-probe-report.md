# Paired label probe: cloud pilot and blocked evaluation

## Outcome

**No transformer checkpoint was evaluated. No new agree/swap/remap model metrics or logit margins are available.** The required Hugging Face checkpoint download failed with `Tunnel connection failed: 403 Forbidden` at `https://huggingface.co/api/models/Bnobvey/icl-lr-race-omniglot`. The running environment's network policy is enforced/restricted and does not allow `huggingface.co`. This is a destination-policy block, not a demonstrated missing model or authentication problem. No policy bypass was attempted.

Completed real work: fetched the pinned source, installed the locked CPU environment, checksum-verified and rebuilt Omniglot data, reproduced the exact split and six historical evaluation banks, built a leakage-free paired bank, ran a real frozen-ResNet feature pilot, and implemented/tested an evaluation-only runner with an exact historical-metric parity gate. Full features were deliberately not regenerated while model weights were blocked.

Evaluation branch: **`timothy/evals`**. Original pilot HEAD and pinned scientific base: **`e6f24d672c93c8f4ffe05ce10460bc7851e55951`**, verified against the remote `refs/heads/maitree/circuit-analysis` in **timothyypark/182-final-proj**. `maitree/circuit-analysis` is a branch of that repository. The briefly requested `Timothy/Evals` branch was preserved, unused. No local AGENTS.md or .agents/skills files were present. During the original pilot, no training, backward passes, optimizer updates, personal hardware, purchases, external messages, pushes, merges, or PRs occurred. The later publication request authorizes committing and pushing only this evaluation setup.

## Matched run and checkpoint selection

Historical run: `results/drawer50/runs/drawer_bursty50/gpt_2l_64d/adamw/seed_0/c0cfd811e8963a70`. Attention LR 0.001, control LR 0.0003, initialization/data seed 0, evaluation seed 31415, 5,000 episodes per historical bank. Full resolved JSON config is the authority; the generic YAML defaults have different LRs. Downloaded config and validation log must match that run exactly.

Selected files under HF `attn0.001_ctrl0.0003/seed0`:

- `step_000000.safetensors`: true initialization is explicitly documented and has a step-0 evaluation log; actual hosted file availability remains unverified.
- `step_010011.safetensors`: best ICL-heldout accuracy among the logged saved checkpoints through 50k, 87.78%. The denser training-validation peak is step 9,375 at 88.50%; that is not assumed to be an available saved checkpoint.
- `step_625000.safetensors`: final checkpoint, explicitly logged.

The downloader first checks the hosted inventory and pins the resolved immutable HF revision. It stops if any selected file is absent; it does not manufacture an initialization or silently substitute checkpoints. SHA256s are retained for every downloaded file. No hosted revision/checkpoint hashes could be verified during this attempt.

The following are **historical repository log values, not reproduced results**. Full categories use the historical `flip_val` bank (including its leakage described below):

| Step | ICL heldout two-choice | Flip two-choice | Flip context full | Flip canonical full | Flip other full | IWL-val full |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 50.84% | 49.84% | 0.02% | 0.00% | 99.98% | 0.00% |
| 10,011 | 87.78% | 55.20% | 23.82% | 13.12% | 63.06% | 3.44% |
| 625,000 | 50.96% | 0.28% | 0.02% | 61.70% | 38.28% | 35.50% |

Sources: `checkpoint_evals.jsonl` for 0 and 10,011; `validation.jsonl` for 625,000. These suggest a useful contrast but do not answer the new remapping experiment. Chance references are 50% for two-choice and 1/7,712 = 0.01297% for each distinct specified label under uniform full-vocabulary guessing.

## Interpreting two-choice chance accuracy

**50% is the expected accuracy under symmetric random guessing between two labels, not a floor.** A finite sample of fair guesses can fall below 50%; a model can also systematically prefer the wrong candidate and score much lower. For 5,000 independent, identically distributed (IID) fair guesses, the standard deviation of the accuracy is sqrt(0.5 × 0.5 / 5,000) = 0.007071 as a proportion, or **0.707 percentage points**. This is **one standard deviation, not a 95% interval**. It is a reference calculation under an IID null, not an uncertainty estimate established for these model scores.

Each checkpoint is evaluated on the same fixed bank, so checkpoint scores share examples and their errors can be correlated. They are not independent repetitions of 5,000 coin flips. Comparisons across checkpoints should preserve this pairing. The new probe additionally repeats drawings and counterbalances within character pairs; its 128 rows per condition are not 128 independent observations, so uncertainty should account for clustering by pair.

Two-choice accuracy compares only the logits of the two candidate labels and ignores every other label. It can count an answer as correct even when a third label has the highest logit overall. The full-vocabulary argmax instead records which label actually wins across all 7,712 outputs of this probe, then classifies that winner as context, canonical, or other (joint/other for agree). Thus near-50% two-choice accuracy alone does not establish that the model is guessing uniformly over its vocabulary or that context and memory win equally often.

A confirmed historical example of a slightly below-50% seed mean comes from the **older four-layer, 50%-bursty SGD experiment**, attention LR 0.03 and control LR 0.0003, at final step 625,000. The metric is **`icl_singh.restricted_accuracy`**, not `icl_heldout`. Each seed used 5,000 episodes with evaluation seed 31415:

| Initialization/data seed | Final two-choice accuracy | Exact historical validation log |
|---:|---:|---|
| 0 | 51.04% | [seed 0, fde07721076c510d](../../results/singh4l/runs/singh4l_bursty50/gpt_4l_64d/sgd_momentum/seed_0/fde07721076c510d/validation.jsonl) |
| 1 | 49.58% | [seed 1, 9cc8b06c1d198b6b](../../results/singh4l/runs/singh4l_bursty50/gpt_4l_64d/sgd_momentum/seed_1/9cc8b06c1d198b6b/validation.jsonl) |
| 2 | 48.92% | [seed 2, 3560179063abe84b](../../results/singh4l/runs/singh4l_bursty50/gpt_4l_64d/sgd_momentum/seed_2/3560179063abe84b/validation.jsonl) |

Their arithmetic mean is (51.04 + 49.58 + 48.92) / 3 = 49.8467%, rounded to **49.85%**. Provenance is the final record of each linked log and its adjacent `config.json`, as stored at the pinned repository commit. These runs used the augmented 1,055/162/406 character split (split seed 1729, 8,440 training labels). They are distinct from the current two-layer, 7,712-label drawer-split AdamW probe. This is a calculation from existing logs, not a new evaluation or a result of the blocked probe; the single-seed IID standard deviation above is not a confidence interval for this three-seed mean.

## Data and feature audit

Both upstream Omniglot archive SHA256s passed the existing loader's checks. The split uses 964 background characters, each with 14 training / 6 held-out drawings, drawer seed 42. Four rotations and optional flip give eight virtual characters per base and 7,712 canonical labels. Evaluation alphabets remain separate. Canonical label = sorted background-character rank × 8 + transform ID; virtual class = base ID × 8 + transform ID. No test-set model evaluation was performed.

Exact reproduced provenance:

- Split: `64608a9045009f64ebff06c6e68e211d5168e76e382b409da6a6e1488d31e122`
- Historical bank: `745f79d251db4556cad94b4051c590b94c2b4ef9e8ad4347df99f073a520e745`
- Canonical mapping: `513e0f545795d3506003c7ed21604521cfa60b3387f388b54f5079045151e1a1`
- New paired-bank content: `5c3a82acbbb5ce113defe4c9e5ecfaaae7659e4a7c3ae89c81764dc673d0e254`

**869 of 5,000 historical flip episodes (17.38%) reuse the exact query drawing as its matching support drawing.** They are preserved solely for baseline parity. This is within-episode image reuse; it does not by itself mean held-out drawings appeared in training.

Frozen encoder pilot used real `ResNet18_Weights.IMAGENET1K_V1`, SHA256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. Existing code preserves dark strokes on white, applies rotation then optional horizontal flip, divides raw pixels by 255, replicates grayscale to RGB, bilinearly resizes to 224 with align_corners=False, and applies ImageNet normalization, without center crop. Encoder is eval/frozen and extraction uses no_grad.

Only one base character × 8 transforms × 20 drawings (160 real images) was extracted to `reports/paired_probe/feature_pilot/`; it is **not** a complete cache. The full expected cache is float32 [1623,8,20,512], 531,824,640 data bytes plus NPY header (~507 MiB). The original training feature hash is not in the committed provenance or documented HF export. Therefore exact feature-byte provenance cannot currently be established; CPU/GPU feature arithmetic can differ. The runner requires matching full-bank accuracy counts before emitting new probe results and writes `parity.json` on mismatch rather than claiming parity.

## Paired pilot protocol and outputs

Seed 20261122; 16 distinct base-character pairs (32 distinct base characters). Both support and query drawings come from each character's six held-out drawings, with distinct support/query exemplar IDs. The same images are reused across all conditions and all checkpoints. Sequence is the existing five-token format: image1, label1, image2, label2, query image. Inference uses `SinghEvalBank`, `SinghClassifier.forward`, eval mode and torch.inference_mode, CPU FP32, four threads.

Each pair crosses two support orders × two query characters × two alternative-label assignments: **128 examples per condition per checkpoint**, planned total 1,152 predictions. Agree/swap intentionally repeat for the two remap assignments, so they each have only 64 unique episodes. The independent sampling unit is 16 pairs, not 128 independent observations. Remap uses two distinct seeded vocabulary IDs outside both canonical IDs, counterbalanced across characters. Global vocabulary-frequency counterbalancing is not claimed for this small pilot.

Example 0: virtual class IDs [733,697,733], exemplar IDs [1,4,2], canonical query 733. Agree prompt [733,697], target 733; swap prompt [697,733], target 697; remap prompt [6986,3439], target 6986. These exact examples will be used at each checkpoint. All 384 planned records are in `paired_bank.json`; no prediction is fabricated.

Outputs after successful parity: every example's IDs, full 7,712-way argmax, exclusive context/canonical/other category (agree uses joint/other only), two-choice correctness, relevant logits, context-minus-competing-prompt margin, and context-minus-canonical margin when distinct. Aggregates include sample counts and mean margins. Ties select the lower vocabulary ID. Canonical agreement is a behavioral category, not proof of a particular causal memorization mechanism.

## Measured cloud resources and validation

Linux x86_64, AMD EPYC 9V74; five visible CPUs, **four CPU-equivalents cgroup quota**, **16 GiB cgroup RAM limit**, no swap. Overlay disk ~63 GiB, ~58 GiB free after setup. Repository workspace ~1.5 GiB, including 960 MiB venv and 432 MiB data; uv cache another ~916 MiB. No GPU used.

| Completed operation | Measured wall time | Peak process/child RSS |
|---|---:|---:|
| Data preparation/download | 9.729 s | 613.3 MiB |
| Full baseline-bank build/hash audit + paired-bank creation | 2.631 s | 335.5 MiB |
| Frozen-ResNet pilot, 160 images, batch 16 (includes weight download/startup) | 8.292 s | 500.2 MiB |

These are individual measured stages, not end-to-end model-evaluation cost. Full regeneration time and transformer-evaluation RAM/time remain unmeasured. A naive pilot extrapolation would be unreliable because its download/startup overhead is included.

Original pilot validation: two focused tests passed (known-answer categories/margins/ties, and deterministic pairing/leakage/counterbalancing); Ruff check and git diff whitespace check passed. Test fixtures are structural/synthetic and are not empirical model results. No broad training-containing test suite was run.

## Resumption

First enable `huggingface.co` in this running cloud environment's network settings. Any actual artifact redirect hosts also need explicit access; they were not discoverable through the blocked initial connection. No request-changes tool was offered. This is a network configuration blocker, not an automatic approval-review rejection.

From the repository root (original cloud path `/workspace/182-final-proj`), with branch `timothy/evals` based on the pinned commit:

```bash
UV_CACHE_DIR=/tmp/icl-uv-cache uv sync --frozen
UV_CACHE_DIR=/tmp/icl-uv-cache uv pip install --python .venv/bin/python safetensors==0.7.0
.venv/bin/python -m icl_dynamics.cli prepare-data --config configs/experiments/drawer_bursty50.yaml
.venv/bin/python scripts/paired_label_probe.py --prepare-only
.venv/bin/python scripts/download_probe_weights.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_HOME=/workspace/182-final-proj/data/torch \
  .venv/bin/python -m icl_dynamics.cli extract-features \
  --config configs/experiments/drawer_bursty50.yaml --device cpu --batch-size 16
.venv/bin/python scripts/paired_label_probe.py --pairs 16 --out reports/paired_probe_run
.venv/bin/python -m pytest -q tests/test_paired_label_probe.py
```

Only run the full feature rebuild after downloading/validating the required weights. A genuine complete cached feature artifact can replace regeneration if provenance is checked. Review `parity.json` before interpreting any probe. The script stops on any historical metric mismatch; investigate CPU/GPU rounding, feature provenance, or source drift rather than silently relaxing the check. Scale to a larger distinct-pair sample only after the bounded pilot passes.


## Publication and reproducibility records

The evaluation setup is prepared for publication on `timothy/evals`; committing it creates a descendant of the scientific base. The runner checks that the base is an ancestor and that tracked `src/` and the matched historical run directory still match it, including working-tree changes. Each future audit records the actual evaluation commit separately from the scientific base. This prevents the evaluation commit itself from invalidating the old exact-HEAD guard. Publication verification includes the two original focused tests, a source-guard rejection test, and a read-only check of the real pinned source; no checkpoint download or model evaluation is needed.

Small original pilot records are preserved in [records/](records/): `audit.json`, `historical_references.json`, `prepare.time.json`, `feature_pilot.json`, and `features_meta.json`. These are original preparation/feature-pilot evidence, not new transformer results. Their original timing and status are retained. The paired episode IDs can be regenerated with the recorded seed and checked against the paired-bank digest in `audit.json`. Raw images, feature arrays, weights, environments/caches, runtime logs, and the generated chat ZIP are intentionally excluded from Git.
