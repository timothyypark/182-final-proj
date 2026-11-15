# Optimizer effects on in-context vs. in-weights learning

Omniglot few-shot classification setup of Chan et al. (2022) and Singh et al. (2023),
used to compare AdamW, SGD+momentum and Muon.

## Setup

- **Data**: 1,623 Omniglot classes, 20 exemplars each, 105x105. Classes are split 75/25:
  1,217 IWL classes with fixed labels (trained on) and 406 held-out ICL classes.
- **Sequences**: 8 labelled context images + 1 query (17 tokens). Bursty = 3x query class,
  3x distractor class, 2 other classes. Non-bursty = 9 iid classes. `--p_bursty` sets the mixture.
- **Model**: ResNet encoder (port of the DeepMind `emergent_in_context_learning` encoder), trained
  jointly with a causal pre-LN Transformer: 3 layers, 8 heads, width 64, 1,600-way output.
- **Optimizers**: `--opt adamw|sgd|muon` applies only to the Transformer weight matrices
  (q, k, v, o, MLP). Everything else (ResNet, label embeddings, LayerNorms, biases, head)
  always uses Adam at lr 3e-4. Linear warmup for 4k steps, then constant LR. Batch 32.
- **Controls**: same `--seed` gives identical initial weights; same `--data_seed` gives the
  identical stream of training batches. The eval set is fixed across steps and runs.

## Metrics (logged every 500 steps to `log.jsonl`)

- `icl/acc2way`: held-out classes, 2-way 4-shot, random labels per sequence; accuracy over the two
  context labels (chance 0.5). `icl/acc` is the unrestricted 1,600-way argmax.
- `iwl/acc`: trained classes with the query class absent from the context.
- `override/acc2way`: two trained classes with swapped labels in context; fraction following the
  context. `override/follows_weights`: fraction answering the memorised label.
- `bursty/acc`: accuracy on bursty training-distribution sequences.

## Files

- `train.py` training + inline evaluation + checkpointing (resumable from `last.pt`)
- `icl/data.py` on-GPU episode sampler, `icl/model.py` model, `icl/muon.py` Muon
- `run_queue.sh` run a job list on one GPU; `pipeline.sh` full sweep, seeds, plots
- `plot.py` curves for a set of runs; `summarize.py` best-LR selection, final figures and tables
- `verify_ckpt.py` checks checkpoints load and reproduce logged accuracy

Checkpoints (`runs/<group>/<run>/ckpt/step_N.pt`) hold model, both optimizer states and the data RNG:
steps 0, 100, 200, 500, 1k, 2k, 5k, then every 2k.

```
python train.py --out runs/demo --opt muon --lr 1e-2 --p_bursty 1.0 --steps 100000
python plot.py runs/sweep_pb1.0/* --out figs/sweep_pb1.0.png
```
