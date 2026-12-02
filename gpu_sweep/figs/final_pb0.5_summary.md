## 50% bursty / 50% non-bursty training

### Learning-rate sweep (seed 0)

| optimizer | lr | status | final train loss | final ICL (2-way) | peak ICL (2-way) | final IWL |
|---|---|---|---|---|---|---|
| AdamW | 3e-05 | done | 0.066 | 0.506 | 0.519 | 0.970 |
| AdamW | 0.0001 | done | 0.053 | 0.505 | 0.518 | 0.967 |
| AdamW | 0.0003 **(best)** | done | 0.050 | 0.499 | 0.518 | 0.972 |
| AdamW | 0.001 | done | 0.090 | 0.714 | 0.801 | 0.958 |
| AdamW | 0.003 | done | 0.154 | 0.508 | 0.519 | 0.927 |
| SGD+momentum | 0.001 | done | 0.045 | 0.502 | 0.518 | 0.981 |
| SGD+momentum | 0.003 | incomplete | 0.039 | 0.497 | 0.518 | 0.979 |
| SGD+momentum | 0.01 **(best)** | done | 0.042 | 0.485 | 0.518 | 0.980 |
| SGD+momentum | 0.03 | done | 0.059 | 0.520 | 0.530 | 0.970 |
| SGD+momentum | 0.1 | done | 0.102 | 0.512 | 0.523 | 0.967 |
| SGD+momentum | 0.3 | done | 4.593 | 0.491 | 0.521 | 0.100 |
| SGD+momentum | 1 | done | 4.974 | 0.495 | 0.525 | 0.033 |
| Muon | 0.0003 **(best)** | done | 0.032 | 0.486 | 0.518 | 0.987 |
| Muon | 0.001 | incomplete | 0.041 | 0.493 | 0.518 | 0.977 |
| Muon | 0.003 | done | 0.047 | 0.501 | 0.518 | 0.967 |
| Muon | 0.01 | done | 0.051 | 0.514 | 0.524 | 0.977 |
| Muon | 0.03 | done | 0.053 | 0.505 | 0.518 | 0.985 |
| Muon | 0.1 | done | 1.066 | 0.499 | 0.526 | 0.498 |
| | | note: best Muon LR is at the edge of the grid | | | | |

### Best LR per optimizer, across seeds (mean, min to max)

| optimizer | lr | seeds | final train loss | peak ICL | step of peak ICL | final ICL | final IWL | final override (follows context) |
|---|---|---|---|---|---|---|---|---|
| AdamW | 0.0003 | 3 | 0.047 (0.045 to 0.050) | 0.521 (0.518 to 0.525) | 0, 51500, 68500 | 0.504 (0.499 to 0.508) | 0.977 (0.972 to 0.981) | 0.000 (0.000 to 0.000) |
| SGD+momentum | 0.01 | 3 | 0.043 (0.041 to 0.046) | 0.524 (0.518 to 0.537) | 0, 1500, 27500 | 0.489 (0.485 to 0.497) | 0.979 (0.973 to 0.984) | 0.000 (0.000 to 0.000) |
| Muon | 0.0003 | 1 | 0.032 (0.032 to 0.032) | 0.518 (0.518 to 0.518) | 0 | 0.486 (0.486 to 0.486) | 0.987 (0.987 to 0.987) | 0.000 (0.000 to 0.000) |
