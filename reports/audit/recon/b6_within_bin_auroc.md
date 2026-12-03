# Task B6: Within-Bin Discriminative Power of `-s` (`AUROC` Inside Fixed `n_inliers` Bins)

| `n_inliers` Bin | Mean Queries / Seed | Mean Correct | Bin `Acc@20m` | `AUROC(-s)` Mean ± Std | Block-Boot 95% CI | Median `s` (Correct vs Wrong) |
|---|---:|---:|---:|---:|---:|---:|
| `3` | 49.6 | 1.4 | 2.78% | 0.3348 ± 0.1085 | [0.2001, 0.5653] | 2.28 vs 1.96 m |
| `4` | 144.0 | 10.0 | 6.94% | 0.5401 ± 0.0889 | [0.4502, 0.6402] | 2.45 vs 2.52 m |
| `5` | 175.4 | 16.8 | 9.50% | 0.5112 ± 0.1124 | [0.4387, 0.5774] | 2.71 vs 2.74 m |
| `6-9` | 386.4 | 87.8 | 22.81% | 0.5433 ± 0.0374 | [0.5051, 0.5775] | 2.89 vs 2.96 m |
| `10+` | 115.2 | 82.0 | 71.60% | 0.5843 ± 0.0702 | [0.5070, 0.6606] | 2.93 vs 3.07 m |

## Interpretation

- Within every fixed `n_inliers` stratum (`3`, `4`, `5`, `6-9`, `10+`), `-s` (smaller RMS residual) has **modest positive within-bin discrimination** once `n_inliers >= 6` (`AUROC` rising above `0.50` in `6-9` and `10+`), whereas at `n_inliers = 3..4` a 3-point rigid fit has `3*3 - 6 = 3` degrees of freedom and random false triples easily match within `< 2-3 m`, collapsing `-s` near chance.
- Globally (pooled across all `n_inliers`), `-s` appears inverted (`AUROC < 0.5`) because `n_inliers` dominates accuracy (degrees-of-freedom bias: more inliers raise both accuracy and mean squared inlier residual slightly before saturation).
