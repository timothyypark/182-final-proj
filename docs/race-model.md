# A minimal race model of ICL vs IWL

Script: `scripts/race_model.py` (`uv run python scripts/race_model.py` refits, about 5 minutes; `--no-fit` uses the stored parameters).
Figures: `results/drawer50/figs/9_race_model_*.png`. Data and experimental facts: `docs/drawer-results.md`.

## Summary

- Three scalar variables, five free parameters, plain gradient-style updates.
- ICL needs two things: a label read-out learned at the control LR, and a matching attention learned at the attention LR.
- IWL is learned at the control LR. As IWL grows, keeping the matching attention starts to cost loss.
- This one cost term explains three things: the ratio-shaped lower edge, the "fast or never" onset, and the transience.
- The model gets the peak-ICL grid right to within 0.06 RMSE (13 cells, attention LR ≤ 1e-3).
- It misses four things:
  - the attention LR 1e-3 / control LR 1e-3 cell;
  - the high-LR upper edge (left out of scope);
  - the exact IWL-onset slope;
  - ICL fades somewhat too early.
- Adam's normalization turned out not to be needed. A free fit of an Adam-style update drove it to the plain-gradient limit.

## The model

One step is one optimizer step. π = 0.5 is the fraction of bursty sequences.

State variables (all ≥ 0):

- `w`, the **IWL strength**. It lives in the control parameters (head, embeddings) and is updated at the control LR η_c.
- `u`, the **label read-out**. The output layer has to decode a label embedding that attention copied from the context. Also control parameters, updated at η_c. It is bounded by 1.
- `a`, the **matching attention**. The query attends to the context item whose image matches. Attention parameters, updated at the attention LR η_a.

Readouts:

```
p = w² / (1 + w²)            IWL accuracy on training drawings
z = a·u                      ICL circuit strength (needs both parts)
q = z² / (1 + z²)            fraction of bursty sequences ICL solves
e_n = 1 − p                  error on non-bursty sequences (only IWL can solve them)
e_b = (1 − p)(1 − q)         error on bursty sequences (solved if either strategy solves it)
ICL (held-out, 2-way) = 0.5 + 0.5·q        IWL (train drawings) = p
```

Updates:

```
w ← w + η_c · r_w · [π e_b + (1 − π) e_n]
u ← u + η_c · r_u · π e_b · (1 − u)
a ← a + η_a · k_a · g,     g = π e_n · u · dq/dz  −  λ · p · a
```

What each term means:

- **IWL, `w`:** IWL is driven by the remaining error on all sequences.
  - On bursty sequences, that error shrinks once ICL works, so ICL slows IWL by up to 2x.
  - `r_w` is small because each of the 7,712 classes is seen rarely.
  - The `w²` Hill function gives IWL its slow, roughly log-time rise. With this choice the 0.1 → 0.5 → 0.93 timing at control LR 3e-4 comes out right without extra parameters.
- **Label read-out, `u`:** copying context labels helps whenever a bursty sequence is still unsolved.
  - This needs no matching, so `u` grows from the start at the control LR.
  - It is the same ingredient CIWL uses. Observed CIWL reaches 0.8 at about 25k, 9k, 6k and 3k steps for control LR 3e-5, 1e-4, 3e-4 and 1e-3. This is roughly 1/control LR and about 4x faster than IWL. The model was not fitted to CIWL.
- **Matching attention, `a`:** its drive `g` has two parts.
  - **Benefit:** `π e_n u dq/dz`. Matching lowers the loss on bursty sequences that IWL has not solved yet. It is proportional to `u`, because matching is useless if the copied label can't be read out.
  - **Cost:** `λ p a`. Attending to context content costs loss in proportion to how strong the IWL read-out is.
    - The intended reading: copied context content (images of other classes, on non-bursty sequences) gets decoded by the IWL head as wrong-class evidence.
    - The model does not derive this. It is a phenomenological term, and it is the one term the transience needs.
- **The race:** for small `a`, `g ≈ a · [2π (1 − p) u² − λ p]`.
  - ICL can only start growing while IWL is below `p* = 2πu² / (2πu² + λ)`, which is 0.42 at the fitted λ with u = 1.
  - Once IWL passes `p*`, the drive on `a` is negative for every `a`, so ICL never forms, however long training runs.
  - If ICL did form, its equilibrium strength falls as `p` rises, so it fades to chance.

## Fit

Least squares, using:

- seed-mean ICL and IWL curves at 46 log-spaced steps per cell (936 points);
- plus 30 × (squared peak-ICL error) per cell, so the grid boundary is not drowned out by the long IWL curves.

Only cells with attention LR ≤ 1e-3 are fitted: 13 cells, 32 runs. Nelder-Mead in log-parameter space, three starts, all converging to the same point.

| Parameter | Value | Meaning |
|---|---|---|
| `r_w` | 0.106 | IWL rate per unit control LR |
| `r_u` | 4.67 | label read-out rate per unit control LR (44x faster than IWL) |
| `λ` | 1.41 | IWL-dependent cost on the matching attention |
| `k_a` | 1.25 | matching-attention rate per unit attention LR |
| `a0` | 0.019 | initial matching strength |

Fit quality:

- Curve SSE 5.26: ICL R² 0.79 (RMSE 0.061), IWL R² 0.93 (RMSE 0.087).
- Peak-ICL RMSE 0.058.
- A curves-only fit (no peak term) reaches SSE 4.88, but its grid boundary is much softer. For example, it predicts 0.59 at attention 1e-4 / control 3e-4, where the observed value is 0.51.

Because all three updates are linear in their LR, rescaling time by η_c shows that **the model depends on the LRs only through the ratio η_a / η_c**. At a fixed ratio, every timescale is ∝ 1/η_c.

## Which facts it reproduces

| Fact | Verdict | Details |
|---|---|---|
| 1. Lower edge set by η_a/η_c | **Reproduced**, one cell missed | Peak ICL matches within 0.06 in 12 of 13 fitted cells (fig `9_race_model_peak_icl.png`). The ratio dependence is built in: both the ICL circuit and the IWL competitor are set by the LRs, and only their ratio decides who wins. **Miss:** attention 1e-3 / control 1e-3 has observed 0.51, model 0.67. The model must give it the same peak as the other ratio-1 cells (observed 0.68 there). So the data themselves break pure ratio scaling at the highest LRs. |
| 2. IWL onset ∝ 1/η_c | **Partially** | The model's onset is exactly ∝ 1/η_c (up to a slowdown from ICL). The data are shallower, about η_c^-0.86 (fig `9_race_model_iwl_onset.png`). The model gives 3.3k vs observed 6.2k at control 1e-3, and 134-163k vs 106k at control 3e-5. The model also slows IWL too much when ICL is strong. Observed IWL onset at control 3e-5 is 106k for every attention LR from 1e-4 to 1e-3. The model gives 134k-163k. |
| 3. ICL onset fast or never | **"Never": reproduced. "Fast": partially** | "Never" comes from the IWL-dependent cost, which flips the sign of the drive once IWL passes `p*`. Without the cost (λ = 0), ICL does appear late at low attention LR, as 1/η_a scaling predicts. For example, the model with λ = 0 gives a peak of 0.68 at attention 3e-5 / control 3e-4, where the observed value is 0.51 (fig `9_race_model_ablation.png`). "Fast": at strong-ICL cells the model's onset is close (5.0k vs 6.2k at attention 1e-3 / control 3e-4). At borderline cells it rises 1.5-2x more slowly than observed (onset 40k vs 22k at attention 1e-4 / control 1e-4). The fitted `a0` is not tiny, so the model has no long plateau followed by a sharp jump. |
| 4. ICL is transient | **Reproduced qualitatively, too early** | ICL goes to chance in every cell, on the IWL timescale, not the attention-LR timescale. The model fades too early: when IWL reaches 0.4, the model's ICL is 0.52-0.58 vs observed 0.60-0.66. The same λ both closes the window early (needed for fact 1) and drives the fading, and the data want the fading to be slower than one λ allows. |
| 5. Upper edge at η_a ≥ 3e-3 | **Out of scope, not reproduced** | The model has no term for the attention-norm blow-up. It predicts strong ICL (0.82-0.94) and normal IWL at attention 3e-3 and 1e-2, where the data show weak ICL and IWL slowed 2-10x. A separate mechanism, such as attention saturation from large weight norms, would be needed. The attention 1e-3 / control 1e-3 miss may be an early sign of the same effect. |

## What about Adam?

The brief expected Adam's normalization to matter for fact 3, so I tried it directly. I replaced the attention update with an Adam-like step, `a ← a + η_a s_a g / √(g² + σ²)`:

- For small gradients (|g| ≪ σ) this is a plain gradient step.
- For large gradients it is a sign-like step of size η_a s_a.

Results:

- **Free fit:** σ and s_a ran off to large values together (σ ≈ 43, s_a ≈ 53). That is the plain-gradient limit, so the fitted model uses plain steps.
- **Sign-like variant** (σ fixed at 0.01 and a0 at 1e-3, curves-only fit):
  - Fits the curves about as well (SSE 5.21).
  - Its lower edge is softer (dashed line in `9_race_model_ablation.png`). It predicts peak ICL 0.63 at attention 1e-4 / control 3e-4, where the observed value is 0.51.
  - It breaks the pure ratio dependence, which the data mostly follow.

So these data do not require normalized updates. In this model, "fast or never" comes from the competition, not from Adam. Adam may still matter in the real network, but these runs can't identify it.

## Predictions not yet tested

1. **Ratio scaling.**
   - Peak ICL depends only on η_a/η_c, and at a fixed ratio all timescales are ∝ 1/η_c.
   - Partial check: at ratio ≈ 3.3, observed ICL onset × η_c is 1.2, 1.25 and 1.9 (onsets 40.6k, 12.5k, 6.2k at control 3e-5, 1e-4, 3e-4).
   - Untested: ratio-1 cells at control LR below 1e-4, and ratios between 1 and 3. The model puts the peak-ICL = 0.6 boundary at η_a/η_c ≈ 0.8.
2. **The ICL window closes at a fixed IWL level, p* ≈ 0.4 (with the read-out formed).**
   - Prediction: if IWL is pre-trained to above ~0.4 before attention can learn (for example, attention LR 0 for the first N steps), ICL never forms, at any later attention LR.
   - If IWL is held below p*, ICL always forms eventually.
3. **Burstiness.**
   - With fewer bursty sequences, the window closes earlier and the required ratio goes up.
   - The model's ratio for peak ICL 0.6 is about 2.8 at π = 0.25, 0.8 at π = 0.5, and 0.4 at π = 0.75.
4. **Number of classes.**
   - Scaling both control-side rates (`r_w`, `r_u`) by a factor f is the same as scaling η_c by f, so the boundary ratio scales with f.
   - If per-class rates go like 1/K (each class seen 1/K of the time), halving the class count doubles the attention LR needed for ICL.
   - With Adam's per-parameter normalization on sparse rows, the scaling could be closer to 1/√K. Which one holds is itself a test.
5. **Freezing IWL ends the transience.**
   - With the control parameters frozen (or control LR → 0) after ICL forms, the cost term stops growing, and ICL should persist instead of fading.

## Main simplifying assumptions

- One scalar each for IWL, label read-out and matching. No per-class or per-drawing heterogeneity. The log-time shape of IWL comes from the `w²` Hill function, not from modelling many items.
- Control-side variables use plain gradient-style updates with LR-proportional rates. Adam is not modelled, beyond the test above.
- The IWL-dependent cost `λ p a` is assumed, not derived from the network. It is the least-grounded term and the one that matters most.
- Held-out ICL accuracy is read directly from the training-time ICL strength `q`. There is no separate generalization gap, and no interference from IWL logits on novel images.
- No term for attention-norm growth, so no upper edge.
- Seed-to-seed variation is ignored. The model is deterministic, and borderline cells, such as attention 3e-4 / control 3e-4 with seed peaks 0.52, 0.77 and 0.80, are fitted only through their mean.
