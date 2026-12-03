# Task A3: Cross-Script & Cross-Commit Comparison (`seed=0`)

## 1. Exact Script Equivalence Verification

| Pair | Common `j` | Bit/Tol Identical? | Max `|Δerr|` (m) | Max `|Δs|` | Max `|Δinl|` | Acc@20m A | Acc@20m B |
|---|---:|:---:|---:|---:|---:|---:|---:|
| full_seed_0 (baseline) vs 1a1d522 run_evaluation | 872 | `True` | 0.000e+00 | 0.000e+00 | 0 | 17.32% | 17.32% |
| per_query_seed_0 (Phase2A) vs baseline-v1 run_evaluation | 872 | `True` | 0.000e+00 | 0.000e+00 | 0 | 25.23% | 25.23% |
| full_seed_0 (1a1d522) vs per_query_seed_0 (baseline-v1) | 872 | `False` | 2.688e+02 | inf | 11 | 17.32% | 25.23% |
| 1a1d522_kept15 vs 1a1d522_kept9 (class ID effect only) | 872 | `False` | 2.688e+02 | inf | 11 | 17.32% | 25.23% |
| 1a1d522_kept15 vs bv1_kept15 (GN init fix effect only) | 872 | `False` | 1.479e-08 | 1.044e-14 | 0 | 17.32% | 17.32% |
| 1a1d522_kept9 vs bv1_kept9 (GN init fix on kept9) | 872 | `False` | 1.485e-08 | 9.770e-15 | 0 | 25.23% | 25.23% |
| bv1_kept15 vs bv1_kept9 (class ID effect on fixed GN) | 872 | `False` | 2.688e+02 | inf | 11 | 17.32% | 25.23% |

## 2. 2x2 Factorial Decomposition on `seed=0` (`872` windows)

| Variant | Commit / GN Init | `kept_ids` | `V_db` | `Acc@20m` | Median err (m) | `n_inliers` P@R=0.20 | PR AUC (`n_inliers`) |
|---|---|---|---:|---:|---:|---:|---:|
| `1a1d522_kept15` | `1a1d522` (`t = mean(P_db)`) | `[2..8, 15]` (Traffic-light) | 1178 | 17.32% | 82.27 | 81.58% | 0.5397 |
| `1a1d522_kept9` | `1a1d522` (`t = mean(P_db)`) | `[2..8, 9]` (Traffic-sign) | 1210 | 25.23% | 60.64 | 81.01% | 0.6171 |
| `bv1_kept15` | `baseline-v1` (`t = T_init[:3,3]`) | `[2..8, 15]` (Traffic-light) | 1178 | 17.32% | 82.27 | 81.58% | 0.5397 |
| `bv1_kept9` | `baseline-v1` (`t = T_init[:3,3]`) | `[2..8, 9]` (Traffic-sign) | 1210 | 25.23% | 60.64 | 81.01% | 0.6171 |

## 3. First 10 of 25 Traced Differing Windows (`stage_trace_25_windows.csv`)

| `j` | `q_V` (old->new) | `matches` (old->new) | `inliers` (old->new) | `old_err_m` | `kept15_newgn_err` | `kept9_oldgn_err` | `new_err_m` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 29 | 53->54 | 262->266 | 10->11 | 11.60 | 11.60 | 18.22 | 18.22 |
| 30 | 53->54 | 262->266 | 11->11 | 16.55 | 16.55 | 14.12 | 14.12 |
| 31 | 53->54 | 262->266 | 10->11 | 37.84 | 37.84 | 9.70 | 9.70 |
| 32 | 52->53 | 257->261 | 12->9 | 1.53 | 1.53 | 14.87 | 14.87 |
| 33 | 52->53 | 257->261 | 8->15 | 18.24 | 18.24 | 2.91 | 2.91 |
| 34 | 56->57 | 280->285 | 9->10 | 15.37 | 15.37 | 14.24 | 14.24 |
| 35 | 56->57 | 280->285 | 11->11 | 6.50 | 6.50 | 15.52 | 15.52 |
| 36 | 58->59 | 290->295 | 6->9 | 36.65 | 36.65 | 41.59 | 41.59 |
| 37 | 60->61 | 300->305 | 9->7 | 13.33 | 13.33 | 11.08 | 11.08 |
| 38 | 64->64 | 315->314 | 9->9 | 17.35 | 17.35 | 51.33 | 51.33 |
