## 100% bursty training

### Learning-rate sweep (seed 0)

| optimizer | lr | status | final train loss | final ICL (2-way) | peak ICL (2-way) | final IWL |
|---|---|---|---|---|---|---|
| AdamW | 3e-05 | done | 0.022 | 0.517 | 0.523 | 0.308 |
| AdamW | 0.0001 **(best)** | done | 0.016 | 0.840 | 0.858 | 0.110 |
| AdamW | 0.0003 | done | 0.031 | 0.960 | 0.963 | 0.020 |
| AdamW | 0.001 | done | 0.042 | 0.885 | 0.933 | 0.038 |
| AdamW | 0.003 | done | 0.471 | 0.759 | 0.816 | 0.037 |
| SGD+momentum | 0.001 **(best)** | done | 0.015 | 0.758 | 0.770 | 0.148 |
| SGD+momentum | 0.003 | incomplete | 0.027 | 0.951 | 0.963 | 0.015 |
| SGD+momentum | 0.01 | done | 0.035 | 0.967 | 0.968 | 0.009 |
| SGD+momentum | 0.03 | done | 0.036 | 0.930 | 0.937 | 0.022 |
| SGD+momentum | 0.1 | done | 4.026 | 0.495 | 0.672 | 0.002 |
| SGD+momentum | 0.3 | done | 1.609 | 0.496 | 0.527 | 0.363 |
| SGD+momentum | 1 | done | 5.389 | 0.504 | 0.527 | 0.012 |
| | | note: best SGD+momentum LR is at the edge of the grid | | | | |
| Muon | 0.0003 **(best)** | done | 0.016 | 0.944 | 0.952 | 0.047 |
| Muon | 0.001 | incomplete | 0.028 | 0.972 | 0.979 | 0.010 |
| Muon | 0.003 | done | 0.029 | 0.972 | 0.984 | 0.010 |
| Muon | 0.01 | done | 0.075 | 0.547 | 0.864 | 0.030 |
| Muon | 0.03 | done | 0.491 | 0.510 | 0.525 | 0.004 |
| Muon | 0.1 | done | 3.405 | 0.496 | 0.521 | 0.002 |
| | | note: best Muon LR is at the edge of the grid | | | | |

### Best LR per optimizer, across seeds (mean, min to max)

| optimizer | lr | seeds | final train loss | peak ICL | step of peak ICL | final ICL | final IWL | final override (follows context) |
|---|---|---|---|---|---|---|---|---|
| AdamW | 0.0001 | 3 | 0.016 (0.016 to 0.017) | 0.836 (0.809 to 0.858) | 99500, 100000, 96500 | 0.827 (0.809 to 0.840) | 0.134 (0.110 to 0.151) | 0.175 (0.155 to 0.216) |
| SGD+momentum | 0.001 | 1 | 0.015 (0.015 to 0.015) | 0.770 (0.770 to 0.770) | 98500 | 0.758 (0.758 to 0.758) | 0.148 (0.148 to 0.148) | 0.054 (0.054 to 0.054) |
| Muon | 0.0003 | 1 | 0.016 (0.016 to 0.016) | 0.952 (0.952 to 0.952) | 98500 | 0.944 (0.944 to 0.944) | 0.047 (0.047 to 0.047) | 0.657 (0.657 to 0.657) |
