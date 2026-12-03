# Task B1: Query Graph Size (`n_q_vertices`) vs. Accuracy

- **Source**: `canonical_seed_0..4.csv` (872 windows/seed, `t_L = 20 m`, block-bootstrap `L = 30`, `B = 1000`)

## 1. Binned Accuracy (`<20`, `20-40`, `41-60`, `61-80`, `81+`)

| Split | Bin | Windows | Share | Acc@20m (mean ± std) | Block-Boot 95% CI | Median err (m) |
|---|---|---:|---:|---:|---:|---:|
| All (j=29..900) | <20 | 63 | 7.2% | 3.17% ± 2.51% | [0.00%, 10.00%] | 142.83 |
| All (j=29..900) | 20-40 | 162 | 18.6% | 13.21% ± 3.17% | [3.50%, 25.36%] | 60.30 |
| All (j=29..900) | 41-60 | 230 | 26.4% | 26.78% ± 2.05% | [16.44%, 36.88%] | 60.67 |
| All (j=29..900) | 61-80 | 238 | 27.3% | 37.56% ± 1.47% | [20.28%, 55.55%] | 43.69 |
| All (j=29..900) | 81+ | 179 | 20.5% | 13.18% ± 2.64% | [7.48%, 20.18%] | 55.77 |
| Dev (j=29..449) | <20 | 12 | 2.9% | 10.00% ± 6.97% | [0.00%, 21.43%] | 45.44 |
| Dev (j=29..449) | 20-40 | 88 | 20.9% | 19.09% ± 2.83% | [4.95%, 39.47%] | 40.50 |
| Dev (j=29..449) | 41-60 | 168 | 39.9% | 26.67% ± 3.19% | [13.29%, 39.07%] | 64.97 |
| Dev (j=29..449) | 61-80 | 97 | 23.0% | 36.91% ± 2.67% | [14.10%, 56.97%] | 47.30 |
| Dev (j=29..449) | 81+ | 56 | 13.3% | 15.71% ± 7.19% | [9.03%, 22.03%] | 40.93 |
| Held-Out (j=480..900) | <20 | 51 | 12.1% | 1.57% ± 1.64% | [0.00%, 4.00%] | 148.02 |
| Held-Out (j=480..900) | 20-40 | 59 | 14.0% | 2.71% ± 1.93% | [0.00%, 7.65%] | 136.68 |
| Held-Out (j=480..900) | 41-60 | 60 | 14.3% | 28.00% ± 1.39% | [13.33%, 38.19%] | 45.71 |
| Held-Out (j=480..900) | 61-80 | 137 | 32.5% | 39.12% ± 0.83% | [13.93%, 64.95%] | 37.61 |
| Held-Out (j=480..900) | 81+ | 114 | 27.1% | 12.98% ± 1.44% | [4.32%, 24.08%] | 69.60 |

## 2. Spearman Rank Correlations & Segment Check

| Split | `N` | Mean/Med `n_q_V` | Spearman `rho(V_q, Acc)` (`p`) | Spearman `rho(V_q, MedErr)` (`p`) | `rho(V_q<=80, Acc)` (`p`) |
|---|---:|---:|---:|---:|---:|
| All (j=29..900) | 872 | 63.5 / 59 | +0.1519 (6.62e-06) | -0.1964 (4.98e-09) | +0.3692 (8.46e-24) |
| Dev (j=29..449) | 421 | 58.9 / 55 | +0.1860 (1.24e-04) | -0.0759 (1.20e-01) | +0.3015 (4.14e-09) |
| Held-Out (j=480..900) | 421 | 68.7 / 68 | +0.1539 (1.53e-03) | -0.3419 (5.44e-13) | +0.4417 (4.27e-16) |

## 3. Conclusion (3 Sentences)

Query graph size exhibits a clear non-monotonic inverted-U relationship with localization accuracy rather than "larger is strictly worse": overall accuracy rises from 3.17% (`<20` vertices) and 13.21% (`20-40`, paper range) to a peak of 37.56% (`61-80`, Spearman `rho = +0.3692` for `V_q <= 80`), before dropping sharply to 13.18% above `80` vertices (where the full-sequence Spearman correlation weakens to `+0.1519`, `p = 6.62e-06`). This inverted-U pattern holds consistently in both disjoint trajectory segments (Dev `61-80`: 36.91% vs `81+`: 15.71%; Held-Out `61-80`: 39.12% vs `81+`: 12.98%), showing it is not an artifact of one road stretch. However, overlapping block-bootstrap 95% confidence intervals across adjacent mid-size bins (and the strong effect in sparse vs. over-dense regions) indicate that over-fragmented/aliased dense graphs (`81+`) hurt localization, while `41-80` vertices actually outperform the sparse `20-40` regime in this reproduction.
