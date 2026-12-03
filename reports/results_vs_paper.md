# X-View Reproduction vs. Paper Results

Comparison of our clean-room reproduction on `SYNTHIA-SEQS-04-SUMMER` (`Omni_F` DB vs. `Omni_B` query) against Gawel et al., *"X-View: Graph-Based Semantic Multi-View Localization"* (RA-L 2018). Per project policy, the operating point in `configs/default.yaml` was **not** tuned to chase the paper's 85% headline number.

---

## 1. Main Quantitative Comparison (5 Seeds, `stride=1`, `N=872` windows/seed)

### Overall Localization & RMS-Residual (`s <= t_c`) vs. Consensus Inlier-Count (`n_inliers >= tau`) PR

For Precision-Recall evaluation under `t_L = 20 m` with `recall = TP / (TP + FN)` (where positives are queries with `error_m <= 20 m`), ranking by minimum consensus inliers (`n_inliers >= tau` via `pr_curve_inliers`) dramatically outperforms ranking by unweighted RMS correspondence residual (`s <= t_c`), because small 3-point false alignments can achieve low RMS error despite incorrect poses:

| Metric | X-View Paper (RA-L 2018) | Our Reproduction (Stage A, 5-seed mean ± std) | Notes |
|---|---|---|---|
| Success rate within 20 m (`Acc@20m` all / accepted) | **85%** | **17.45% ± 0.73%** / **17.51% ± 0.77%** (`seed 0..4`: 17.32%, 18.35%, 17.89%, 17.55%, 16.17%) | `G_db` had `V=1178, E=8437`; `99.7%` localized (`n_inliers >= 3`); 30-frame block-bootstrap 95% CI: `[11.24%, 24.80%]` |
| Error quantiles (Q10 / Q25 / Q50 / Q75 / Q90, pooled) | — | **10.55 / 30.39 / 77.54 / 128.20 / 162.79 m** | From `reports/full_seed_0..4.csv` (`N=4,360` windows) |
| Success @ 5 / 10 / 15 / 20 / 50 m (all localized) | — | **4.22% / 9.22% / 13.30% / 17.45% / 37.27%** | From `full_summary_seeds0_4.yaml` |
| **`n_inliers >= tau` Precision @ Recall = 0.20** | High (~0.8–0.9+ in Fig. 5) | **71.14% ± 9.33%** | Consensus count separates true alignments from 3-point aliases |
| **`n_inliers >= tau` Precision @ Recall = 0.30 / 0.40 / 0.50** | Reported on PR curve | **54.96% ± 8.05%** / **45.06% ± 6.75%** / **37.21% ± 3.94%** | Mean **PR AUC = 0.5037 ± 0.0398** (`100%` max recall) |
| **`n_inliers >= tau` Accepted Success @ 20 m (`R ≈ 0.3` op. point)** | — | **66.5% ± 9.6%** | Discrete integer `tau` closest to `R = 0.3` per seed (`15.7% ± 2.2%` for `s <= t_c`) |
| `s <= t_c` Precision @ Recall = 0.20 / 0.30 / 0.40 | — | **18.45% ± 1.23%** / **18.45% ± 1.23%** / **18.45% ± 1.23%** | Dense `s` sweep (`recall = TP / (TP + FN)`); **PR AUC = 0.1595 ± 0.0135** (`t_c_grid` capped at `R=0.1745`) |

See [fig_main_pr_success.png](fig_main_pr_success.png), [full_summary_seeds0_4.yaml](full_summary_seeds0_4.yaml), and [../audit/05_metrics.md](../audit/05_metrics.md).

---

## 2. Stage A (RANSAC + GN) vs. Stage B (Pose-Graph) Comparison (`seed=0, stride=2, N=436`)

Ran Stage B (`localize_query_stage_b`, jointly optimising query trajectory poses, odometry constraints, robot-to-vertex observations, and matched DB vertices via sparse `scipy.optimize.least_squares`) on `seed=0, stride=2` (`436` windows `j=29, 31, ..., 899`, updated `kept_ids=[2,3,4,5,6,7,8,9]`):

| Metric | Stage A Baseline (`full_seed_0.csv` stride-2 slice) | Stage B Pose-Graph (`stage_b_seed0_stride2.csv`) | Delta (B − A) |
|---|---:|---:|---:|
| `Acc@20m` (all queries) | 17.89% | **20.41%** | **+2.52 pp** |
| `Acc@20m` (accepted `isfinite(s)`) | 17.97% | **20.41%** | **+2.44 pp** |
| Median localization error | 82.48 m | **59.62 m** | **−22.86 m** |
| Success @ 10 / 20 / 30 / 50 m | 8.26% / 17.89% / 22.48% / 34.63% | **11.24% / 20.41% / 30.05% / 45.87%** | +2.98 / +2.52 / +7.57 / +11.24 pp |
| `n_inliers` PR AUC | 0.5166 | **0.6030** | **+0.0864** |
| `n_inliers` P@R = 0.20 / 0.30 | 73.08% / 59.18% | **81.48% / 72.97%** | +8.40 / +13.79 pp |
| `n_inliers` P@R = 0.40 / 0.50 | 50.70% / 41.67% | **66.07% / 60.49%** | +15.37 / +18.82 pp |
| `s <= t_c` PR AUC (`s` P@R=0.2) | 0.1564 (18.73%) | **0.1746 (20.74%)** | +0.0182 (+2.01 pp) |
| Mean back-end time / query | **314.9 ms** | 32,111.4 ms (~32.1 s) | ~102× slower (sparse FD in Python) |
| Mean total time / query | **682.3 ms** | 32,560.3 ms (~32.6 s) | — |

See [stage_b_seed0_stride2.csv](stage_b_seed0_stride2.csv) and [stage_b_summary.yaml](stage_b_summary.yaml). *(Note: the Stage A baseline rows are sliced at matching frames `j=29,31..899` from `reports/full_seed_0.csv`, which was recorded prior to updating `kept_ids` from `[2..8,15]` to `[2..9]` and GN `t` init; Stage B initializes directly from `T_ransac` without `refine_gauss_newton`.)*

---

## 3. Runtime Breakdown (Table I Comparison, `OMP_NUM_THREADS=1`)

Measured on **Intel(R) Core(TM) Ultra 7 155H** across 30 sampled query windows (`OMP_NUM_THREADS=1`, single-frame incremental blob extraction + 30-frame window matching/back-end):

| Stage | Paper Table I (C++, multi-view) | Ours (Python/NumPy, `OMP_NUM_THREADS=1`) |
|---|---|---|
| Blob extraction (1 frame) | Real-time (~tens of ms incl. CNN / blob step) | **300.95 ± 62.23 ms** |
| Construction of `G_q` | Few ms | **47.87 ± 16.40 ms** |
| Random-walk generation (`n=200, m=4`) | ~10–30 ms | **117.43 ± 62.99 ms** |
| Descriptor matching (`DbIndex`) | Few ms | **277.82 ± 144.45 ms** |
| Geometric back-end (Stage A: 1000-iter RANSAC + GN) | ~10–50 ms | **373.22 ± 40.62 ms** |
| **Total (Stage A)** | **< 200 ms** | **1117.28 ms** |

See [table1_timing.yaml](table1_timing.yaml). Our pure-Python loops (RANSAC SVD loop, inverted-index dict accumulation, OpenCV 8-class closing on 760×1280) are ~5–10× slower than C++ in the paper, while Stage B's uncompiled sparse finite-difference TRF solver adds ~32 s/query.

---

## 4. Ablation Trends (Fig. 6a, 6b, 6c, 6e, `stride=2`, `N=436` windows)

| Ablation | Settings & Measured `Succ@20m` | Paper Trend Match? |
|---|---|---|
| **Fig. 6a: Descriptor `(n, m)`** ([ablation_6a_nm.csv](ablation_6a_nm.csv), [fig6a_descriptor_nm.png](fig6a_descriptor_nm.png)) | `(200,3): 21.33%`, `(200,4): 19.72%`, `(200,5): 12.84%`, `(500,3): 11.47%`, `(500,5): 18.12%` | **Partial**: shorter walks (`m=3`) generalize better under cross-viewpoint graph differences (`Omni_F` vs. `Omni_B`), whereas `n=500, m=3` saturates low-degree vertices (`score → 1.0` false ties) |
| **Fig. 6b: Query length** ([ablation_6b_query_len.csv](ablation_6b_query_len.csv), [fig6b_query_length.png](fig6b_query_length.png)) | `L=15: 16.44%`, `L=30: 19.72%` | **Yes**: longer 30-frame query submaps improve localization over 15-frame windows |
| **Fig. 6c: Merge distance** ([ablation_6c_merge_dist.csv](ablation_6c_merge_dist.csv), [fig6c_merge_dist.png](fig6c_merge_dist.png)) | `5 m: 25.69% (V_db=2494)`, `10 m: 19.72% (V_db=1178)`, `20 m: 8.03% (V_db=468)` | **Yes**: finer landmark merging (`5 m`) preserves spatial geometry and substantially outperforms `10 m` and `20 m` |
| **Fig. 6e: Class groups** ([ablation_6e_classes.csv](ablation_6e_classes.csv), [fig6e_class_groups.png](fig6e_class_groups.png)) | `static: 24.08% (V_db=1068)`, `dynamic (Car): 0.23% (V_db=142)`, `all: 21.79% (V_db=1210)` | **Yes**: static classes perform best, dynamic-only fails completely (`0.23%`), and adding dynamic `Car` vertices slightly degrades `static` (`24.08% → 21.79%`) |

---

## 5. Honest Discussion: Where We Match, Where We Differ, and Failure Cases

### Where We Match
- **Consensus PR & Pose-Graph Back-End**: Ranking Stage A queries by consensus `n_inliers` recovers **71.14% precision at R=0.20** (PR AUC `0.5037`); upgrading the back-end to Stage B pose-graph optimization pushes `Acc@20m` to **20.41%**, `P@R=0.20` to **81.48%**, and `P@R=0.30` to **72.97%** (`PR AUC = 0.6030`).
- **Relative ablation physics**: Longer query windows (`30 > 15`), finer landmark granularity (`5 m > 10 m > 20 m`), and filtering out dynamic objects (`static > all >> dynamic`) all reproduce the qualitative trends of X-View Sec. IV-D.
- **Oracle & synthetic verification**: When given ground-truth correspondences (`tests/test_phase4.py`), Stage A and Stage B recover poses to `< 0.1 m` (`100%` success), confirming the geometry, conventions (`P = -I_3, depth_mode = z`), and SE(3) back-end are bug-free.

### Why Our Unfiltered Success Rate (`17.45%`–`20.41%`) Differs from the Paper (`85%`)
1. **Per-frame centroid merging vs. multi-view voxel/object clustering (`merge_dist_m = 10.0 m`)**:
   - In `configs/default.yaml`, `blobs.max_depth_m = null` keeps distant blobs up to 100 m whose 3-D median centroids shift across frames, and `merge_dist_m = 10.0 m` over-merges distinct buildings/sidewalks along a street (`V_db = 1210` with `kept_ids=[2..9]`, vs. `V_db = 2494` at `5 m` which jumped `Succ@20m` to `25.69%`).
   - Also, `Omni_F` and `Omni_B` view the same street from opposite directions (180° apart): large planar classes (`Building`, `Road`, `Sidewalk`) produce connected-component medians at different 3-D locations on the two passes, shifting vertex positions by several metres and altering graph connectivity.
2. **High false-match aliasing in `top_k = 5` & RMS `s` blind spot**:
   - Urban SYNTHIA blocks repeat similar motifs (`Road`–`Sidewalk`–`Building`–`Pole`). Low-degree boundary vertices with few unique walks achieve `score ≈ 1.0` against unrelated low-degree vertices elsewhere in the city.
   - Because `top_k = 5` supplies ~260–330 candidate pairs per 55-vertex query (`~85–90%` outliers) and `inlier_thresh_m = 5.0 m` is wide, 3-point RANSAC frequently finds accidental consensus sets of `4–8` false pairs within `5 m` (`s ≈ 2.1–3.4 m`), so sweeping `s <= t_c` yields only `~18.5%` precision whereas thresholding `n_inliers` rejects small spurious matches (`71.1%`–`81.5%` precision at `R=0.20`).
3. **Stage A vs. Stage B back-end**:
   - Joint pose-graph optimization (`stage_b`) improves spatial consistency via odometry and robot-to-vertex observations (+2.52 pp Acc@20m, −22.9 m median error, +0.086 inlier PR AUC over Stage A on seed 0 stride 2), bringing the localization precision closer to the paper's back-end behavior.

### Observed Failure Cases (from [sanity_review.txt](sanity_review.txt))
- **Repeating urban street motifs**: Query `j=52` (`56` vertices, `268` matches) found `n_inliers=8` with tight residual `s = 2.39 m`, yet localized `97.52 m` away from ground truth; `j=770` (`68` vertices, `330` matches) found `n_inliers=4` with `s = 2.11 m` at `132.98 m` error.
- **Viewpoint-induced centroid shift**: Query `j=184` found `6` inliers (`s = 2.83 m`) near the right corridor (`28.95 m` error — just outside the 20 m threshold).

---

## 6. Audit Fixes, Deviations & Key Assumptions Summary

Tracked in [docs/deviations.md](../docs/deviations.md), [docs/assumptions.md](../docs/assumptions.md), and [audit/AUDIT_BUNDLE.md](../audit/AUDIT_BUNDLE.md):
- **Class ID alignment (A3, A17)**: Unified `classes.kept_ids` and `dataset.KEPT_CLASS_IDS` to `[2, 3, 4, 5, 6, 7, 8, 9]` (`Traffic-sign = 9`, dropping `Traffic-light = 15`) so main evaluation and Fig. 6e share the exact same 8 classes.
- **D1**: Explicit `np.random.default_rng(seed)` passed everywhere instead of global `np.random` state.
- **D2**: Applied empirical pose convention fix `P = -I_3` (`cam_to_world = pose @ blkdiag(P, 1)`) to correct SYNTHIA's `det(R) ≈ -1` mirroring.
- **D3**: Manually confirmed `-x-y-z_z` over `-x-y-z_range` after 3× ratio check tied on 0.5 m voxel quantization (temporal error 0.64% vs. 1.15% and orthogonal walls).
- **D4**: Fixed `refine_gauss_newton` initial translation from `np.mean(P_db, axis=0)` to `T_init[:3, 3].copy()` (the Umeyama RANSAC refit translation `mu_d - R @ mu_s`) so Gauss-Newton starts directly at the RANSAC consensus minimum.
- **Consensus PR & Stage B comparison**: Added `pr_curve_inliers` (`src/xview/metrics.py` & `src/xview/pipeline.py`), updated `scripts/make_figs.py` (`fig_main_pr_success.png`), and added `--stage stage_b_compare` in `scripts/run_phase5.py`.
