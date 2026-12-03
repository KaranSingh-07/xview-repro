# Task B5: Selection Protocol, Local Data Inventory & Dev/Held-Out Leakage Check

## 1. Local SYNTHIA Dataset Check

- **Local directories in `data/synthia/`**: `['SYNTHIA-SEQS-04-SUMMER']` (only 1 sequence on disk: `SYNTHIA-SEQS-04-SUMMER`, `901` frames `0..900`, total `Omni_B` path length `936.0 m`).
- Because no held-out SYNTHIA sequence (e.g., Seq 02 / 05 / Winter / Fall) exists locally, Q3d used a temporal block split of `SYNTHIA-SEQS-04-SUMMER` into `Dev` and `Held-Out` with a 30-frame buffer gap so no query window shares a single camera frame.

## 2. Disjoint Split & Spatial Proximity / Leakage Check

- **Dev**: `j = 29..449` (`421` windows; camera frames `0..449`).
- **Buffer Gap (excluded)**: `j = 450..479` (`30` windows; guarantees zero frame overlap between Dev and Held-Out 30-frame windows).
- **Held-Out**: `j = 480..900` (`421` windows; camera frames `451..900`).
- **Nearest Dev pose distance from Held-Out (3D Euclidean)**: min `0.16 m` (`j=827` vs `dev j=265`), median `52.27 m`, mean `49.89 m`, max `111.91 m`.

| Radius `r` | Held-Out queries within `r` of any Dev pose (`3D`) | Fraction |
|---:|---:|---:|
| <= 5 m | 78 / 421 | 18.53% |
| <= 10 m | 94 / 421 | 22.33% |
| <= 20 m | 108 / 421 | 25.65% |
| <= 30 m | 124 / 421 | 29.45% |
| <= 50 m | 173 / 421 | 41.09% |

## 3. Selection Protocol Note

- **Shared `G_db` vs. Query Independence**: Both Dev and Held-Out localizations query against the **same `Omni_F` `G_db`** (as required by global localization inside the sequence map). Frame-level query independence holds (`0` shared query frames due to the 30-frame gap), and spatial overlap at `<= 20 m` is **25.65%** (108/421 Held-Out queries near the split boundary or revisit).
- **Tuned vs. Untuned Methods**: Only `rms_with_min_inliers (-s, k_min)` selected a hyperparameter (`k_min=9`) on Dev (`j=29..449`) before evaluation on Held-Out; fixed parameter-free baselines (`-s` baseline, `n_inliers`, `inlier_ratio`, `-mean_inlier_dist`, `-rms_all_matches`) required zero Dev tuning.
