Values at step 400,000 (all seeds reach it), frozen / baseline, mean over seeds.

| condition | seeds (frozen / base) | ICL held-out: full model | ICL held-out: context reading removed | Layer 2: query → matching label | Attention grad norm (bursty seqs) | IWL held-out drawings | Flip margin: context read (+ = follow context) | Flip margin: own path (− = memorized label) |
|---|---|---|---|---|---|---|---|---|
| attn 0.001, ctrl 0.0003, attention frozen at 12,500 | 5 / 5 | 0.52 / 0.51 | 0.50 / 0.50 | 0.18 / 0.06 | 0.19 / 0.04 | 0.35 / 0.36 | 0.28 / -4.08 | -28.45 / -24.29 |
| attn 0.001, ctrl 0.0003, control frozen at 12,500 | 5 / 5 | 0.90 / 0.51 | 0.50 / 0.50 | 0.66 / 0.06 | 0.82 / 0.04 | 0.07 / 0.36 | 6.44 / -4.08 | -4.49 / -24.29 |
| attn 0.0001, ctrl 0.0003, control frozen at 6,250 | 5 / 5 | 0.92 / 0.50 | 0.50 / 0.50 | 0.76 / 0.37 | 1.92 / 0.10 | 0.03 / 0.36 | 4.30 / -5.19 | -1.84 / -26.01 |
| attn 0.0001, ctrl 0.0003, control frozen at 50,000 | 5 / 5 | 0.51 / 0.50 | 0.51 / 0.50 | 0.34 / 0.37 | 0.27 / 0.10 | 0.34 / 0.36 | -3.86 / -5.19 | -17.05 / -26.01 |
