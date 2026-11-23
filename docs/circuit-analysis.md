# Why the learning-rate ratio decides ICL vs IWL: a circuit-level account

This note explains the main result of the LR study (ICL appears only when the attention
learning rate is high relative to the control learning rate, and it is transient when it
appears) by looking inside the trained models. Everything here is computed from the 32
runs on the Hugging Face release (`Bnobvey/icl-lr-race-omniglot`, 40 checkpoints per
run, drawer split, 50% bursty) plus 8 new runs with a parameter group frozen mid-training.

Scripts: `scripts/circuit_analysis.py` (per-checkpoint measurements),
`scripts/plot_circuit.py` (figures C1 to C6, `circuit_summary.md`),
`scripts/plot_freeze.py` (figure C7, `freeze_summary.md`), and the
`--freeze-group / --freeze-at-step` options added to `singh-train`.
Figures are in `results/drawer50/figs/`, raw measurements in `results/drawer50/circuit/`.

## Short version

1. The in-weights solution does not need the attention weights to change much, but it does
   need the control parameters (feature projection, label embedding, output head). It
   therefore forms at a speed set by the control LR.
2. The in-context solution lives in the attention weights (query reads the matching
   context label through layer 2, after layer 1 has bound each label to its image). It can
   only be learned while the bursty training sequences still produce a loss, because that is
   the only part of the data where context is informative.
3. The gradient reaching the attention path on bursty sequences rises and then collapses at
   exactly the step where training accuracy on bursty sequences saturates. The control LR
   sets that step (about 4k steps at 1e-3, about 60k at 3e-5). ICL forms only if the
   attention path can build its circuit inside that window. That is the race, measured
   directly.
4. The causal test confirms it. With attention LR 1e-4 and control LR 3e-4 the baseline
   never shows ICL. Freezing the control parameters at step 6,250 makes the same attention
   LR reach 0.92 ICL (5 seeds). Freezing them at step 50,000, after memorisation is complete, does
   nothing. With attention LR 1e-3 (ICL peaks at 0.88 then fades to chance), freezing the
   control parameters at the peak keeps ICL at 0.91 to the end of training, while freezing
   the attention parameters at the peak does not stop the fade.
5. Transience is driven by the control parameters, not by the attention weights. When
   control is frozen, ICL and the attention pattern behind it stay put. When attention is
   frozen, ICL still fades: the control parameters keep strengthening the memorised path and
   also change the representations the fixed attention weights read, so attention to the
   matching label decays anyway (0.75 to 0.18, figure C8).

## Measurements

All measurements are taken at the query position of the final residual stream.
Because the model is attention-only with pre-LayerNorm blocks, the final residual is an
exact sum of six terms: the direct path (projected query image), the position embedding,
and for each layer the part of the attention output that came from attending to the
query's own token (self) and the part that came from the context tokens (ctx). The split is
exact because attention output is linear in the values once the weights are fixed.

Ablations (figure C1) replace one term by its mean over the evaluation bank, so the model
stays in distribution. Margins (figures C2, C2b) push each term through the frozen final
LayerNorm and head to get its contribution to the logit difference between the two
candidate labels. Attention statistics (figure C4) read the attention weights directly.
Gradient norms (figures C3, C5) are per parameter group on a fixed batch of 4096 training
sequences, separated into bursty and non-bursty sequences.

### Where each strategy lives (C1)

Removing context reading leaves IWL untouched on every run and sends ICL to chance.
Removing self-attention leaves ICL untouched and costs IWL about a third of its accuracy.
The direct image-to-head path on its own gives at most 0.07 accuracy on the memorised
classes. So the in-weights solution is not "the head memorises the projected image"; it is
carried by attention acting on the query's own token, which makes it a joint product of the
attention weights and the control parameters. This is why the attention LR also shifts
memorisation speed slightly and why the two strategies compete for the same blocks.

### Context is also used to memorise (C1, C2)

On flip episodes (context label contradicts the memorised label) removing context reading
drops the memorised-label answer rate from about 0.85 to 0.35. Attention statistics show
why: on these episodes the query attends to the matching context image, not only its label.
The model uses the context image as a second copy of the query to confirm the memorised
class. That is the cooperation side of the coopetition described by Singh et al. (2025),
visible in the attention weights.

### The gradient window (C3, C5, C6)

On bursty sequences the attention-group gradient norm rises during the first few thousand
steps, peaks, and then falls by one to two orders of magnitude. The fall lines up with the
step at which accuracy on bursty training sequences passes 0.9. Lowering the control LR
delays that step and widens the window; raising it closes the window before the attention
circuit exists. Across the grid, peak ICL is a function of when the bursty task is solved:
runs that solve it before about 15k steps never show ICL, runs that solve it after 20k
steps reach 0.9 or better (C6, left). ICL onset, where it happens, tracks the same step
(C6, right).

There is an upper limit as well. At attention LR 3e-3 the bursty task is solved late (100k
to 200k steps at the low control LRs) and yet peak ICL is only 0.52 to 0.67. In those runs
the attention-group gradient norm is about ten times smaller than at 1e-3 from the start,
and the q/k/v/o weight norms grow much faster (C4, right panel). The window is open but the
attention path has moved into a regime where it no longer receives a usable gradient. So
the ratio story holds within the range where the attention LR is itself stable
(1e-4 to 1e-3 here); above that the attention LR, not the race, is the limiting factor.

### Causal test by freezing (C7)

The frozen group has its learning rate set to zero from the freeze step on; everything else is identical to the
baseline run with the same seed. Five seeds per condition. Seeds 0-1 ran to 625k steps against the released grid runs;
seeds 2-4 have their own unfrozen baselines and are compared at the last step both reached (about 415k-430k).
Mean ± s.d. over seeds (`results/drawer50/figs/freeze_summary.md`).

| attn LR | ctrl LR | frozen | at step | ICL peak (frozen / baseline) | ICL at end | IWL val at end | flip memorised at end |
|---|---|---|---|---|---|---|---|
| 1e-4 | 3e-4 | control | 6,250 | 0.93 ± 0.01 / 0.51 | 0.92 ± 0.02 / 0.50 | 0.03 / 0.36 | 0.03 / 0.62 |
| 1e-4 | 3e-4 | control | 50,000 | 0.52 ± 0.01 / 0.51 | 0.51 ± 0.01 / 0.50 | 0.34 / 0.36 | 0.83 / 0.62 |
| 1e-3 | 3e-4 | control | 12,500 | 0.92 ± 0.04 / 0.85 | 0.91 ± 0.06 / 0.51 | 0.06 / 0.36 | 0.06 / 0.62 |
| 1e-3 | 3e-4 | attention | 12,500 | 0.86 ± 0.09 / 0.85 | 0.51 ± 0.01 / 0.51 | 0.36 / 0.36 | 0.47 / 0.62 |

Reading the rows:

- Row 1. An attention LR of 1e-4 is plenty to learn ICL. The baseline fails only because the
  control path solves the bursty task first.
- Row 2. Once the task has been memorised there is no signal left, and freezing the control
  parameters afterwards cannot bring ICL back.
- Row 3. ICL is stable for the remaining 600k steps if the control parameters stop moving.
  The in-context circuit does not decay on its own: with control frozen, layer-2 attention
  to the matching label stays near 0.7 (baseline falls to 0.06).
- Row 4. Freezing the attention parameters does not protect ICL. The fade is driven by the
  control parameters (feature projection, label embedding, head) being repurposed for the
  in-weights solution. Figure C8 shows two effects. The memorised path grows (own-path flip
  margin -28 vs -24 in the baseline), and the attention pattern erodes even though q/k/v/o
  are fixed (attention to the matching label 0.18 vs 0.06 baseline, down from 0.75), because
  the embeddings and projection it reads keep moving. Memorisation on flip episodes ends
  lower (0.47 vs 0.62), consistent with the self-attention part of the in-weights path
  being locked.

### Inside the frozen models (C8)

`scripts/plot_freeze_circuit.py` runs the same circuit measurements on all 26 freeze and
baseline models (`results/drawer50/circuit_freeze/`, table in
`results/drawer50/figs/freeze_circuit_summary.md`, values at step 400k, 5 seeds):

| condition | ICL | attn to matching label | attn grad (bursty) | IWL val | flip ctx margin | flip own margin |
|---|---|---|---|---|---|---|
| attn 1e-3, attention frozen @12.5k | 0.52 / 0.51 | 0.18 / 0.06 | 0.19 / 0.04 | 0.35 / 0.36 | +0.3 / -4.1 | -28.5 / -24.3 |
| attn 1e-3, control frozen @12.5k | 0.90 / 0.51 | 0.66 / 0.06 | 0.82 / 0.04 | 0.07 / 0.36 | +6.4 / -4.1 | -4.5 / -24.3 |
| attn 1e-4, control frozen @6.25k | 0.92 / 0.50 | 0.76 / 0.37 | 1.92 / 0.10 | 0.03 / 0.36 | +4.3 / -5.2 | -1.8 / -26.0 |
| attn 1e-4, control frozen @50k | 0.51 / 0.50 | 0.34 / 0.37 | 0.27 / 0.10 | 0.34 / 0.36 | -3.9 / -5.2 | -17.1 / -26.0 |

(frozen / baseline). Freezing control early keeps the attention gradient on bursty
sequences alive (about 20x the baseline), and the attention circuit then forms: attention to
the matching label rises from 0.44 to 0.76 after the freeze, and ICL follows. Freezing at
50k leaves nothing to rescue because the attention gradient has already collapsed.

## Caveats

- Five seeds per freeze condition (three of them stopped at about 420k steps) and two seeds per grid cell; the effects are far larger
  than the seed spread but the numbers should be read as such.
- Mean-ablation measures what the model does when a path is neutralised, not what it would
  have learned without it. The freeze runs are the causal evidence; the ablations locate the
  circuits.
- "Attention" and "control" are the optimiser groups of the original study. The analysis
  shows the in-weights solution uses both groups, so the ratio should be read as controlling
  the timing of the race rather than as one LR per strategy.
