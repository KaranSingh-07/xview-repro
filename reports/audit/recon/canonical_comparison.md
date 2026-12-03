# Task A5: Canonical 5-Seed Numbers (`baseline-v1` vs. Archived `1a1d522`)

- **Canonical entry point**: `xview.pipeline.run_evaluation` (stride=1, 872 windows/seed, seeds `0..4`)
- **Config**: `configs/default.yaml` at `baseline-v1` (`classes.kept_ids = [2, 3, 4, 5, 6, 7, 8, 9]`, `V_db = 1210`, `E_db = 9102`)

| Metric (mean ± std across seeds 0..4) | Archived `1a1d522` (`full_seed_*`) | Canonical `baseline-v1` (`run_evaluation`) |
|---|---:|---:|
| Unfiltered `Acc@20m` | 17.45% ± 0.82% | 22.71% ± 1.61% |
| Accepted `Acc@20m` (`success_at_d[20]`) | 17.45% ± 0.82% | 22.71% ± 1.61% |
| Accepted fraction | 99.68% ± 0.32% | 99.84% ± 0.06% |
| Median error (m) | 78.2510 ± 5.5311 | 59.5157 ± 2.8788 |
| `n_inliers` P@R=0.20 | 71.14% ± 10.43% | 87.21% ± 4.58% |
| `n_inliers` P@R=0.30 | 54.96% ± 9.00% | 80.19% ± 6.57% |
| `n_inliers` P@R=0.40 | 45.06% ± 7.55% | 69.00% ± 6.29% |
| `n_inliers` PR AUC | 0.4957 ± 0.0433 | 0.6288 ± 0.0260 |
| `s` PR AUC | 0.0273 ± 0.0036 | 0.0444 ± 0.0082 |

## Equivalence Check vs. Phase 2A (`per_query_seed_0..4.csv`)

| Seed | Windows | `max|Δerror_m|` | `max|Δn_inliers|` |
|---:|---:|---:|---:|
| 0 | 872 | 0.000e+00 | 0 |
| 1 | 872 | 0.000e+00 | 0 |
| 2 | 872 | 0.000e+00 | 0 |
| 3 | 872 | 0.000e+00 | 0 |
| 4 | 872 | 0.000e+00 | 0 |
