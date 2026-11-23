| attn LR | ctrl LR | frozen | at step | seeds | steps done | ICL peak (frozen / baseline) | ICL at end (frozen / baseline) | IWL val at end (frozen / baseline) | flip memorized at end (frozen / baseline) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 0.0003 | control | 6,250 | 2 | 625,000 | 0.94 / 0.52 | 0.94 / 0.50 | 0.03 / 0.35 | 0.03 / 0.61 |
| 0.0001 | 0.0003 | control | 50,000 | 2 | 625,000 | 0.53 / 0.52 | 0.51 / 0.50 | 0.34 / 0.35 | 0.83 / 0.61 |
| 0.001 | 0.0003 | control | 12,500 | 2 | 625,000 | 0.95 / 0.88 | 0.95 / 0.51 | 0.06 / 0.35 | 0.04 / 0.61 |
| 0.001 | 0.0003 | treatment | 12,500 | 2 | 625,000 | 0.92 / 0.88 | 0.51 / 0.51 | 0.35 / 0.35 | 0.46 / 0.61 |
