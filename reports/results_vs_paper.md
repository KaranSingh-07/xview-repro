# X-View Reproduction vs. Paper Results

Comparison of our clean-room reproduction on `SYNTHIA-SEQS-04-SUMMER` (`Omni_F` DB vs. `Omni_B` query) against Gawel et al., *"X-View: Graph-Based Semantic Multi-View Localization"* (RA-L 2018). Per project policy, the operating point in `configs/default.yaml` was **not** tuned to chase the paper's 85% headline number.

---

## 1. Main Quantitative Comparison (5 Seeds, `stride=1`, `N=872` windows/seed)

| Metric | X-View Paper (RA-L 2018) | Our Reproduction (Stage A, 5-seed mean ± std) | Notes |
|---|---|---|---|
| Success rate within 20 m | **85%** | **17.45% ± 0.73%** (`seed 0..4`: 17.32%, 18.35%, 17.89%, 17.55%, 16.17%) | `G_db` has `V=1178, E=8437`; `99.7%` of queries have ≥3 RANSAC inliers |
| Success @ 5 / 10 / 15 / 20 m | — | **4.22% ± 0.37%** / **9.22% ± 0.67%** / **13.30% ± 0.39%** / **17.45% ± 0.73%** | Increases smoothly to **37.27% ± 1.72%** at 50 m |
| Precision @ Recall = 0.20 | High (~0.8–0.9+ in Fig. 5) | **n/a** (`0/5` seeds reached `R=0.20` at default `merge=10m`, `n=200, m=4`) | Reached in ablations: `merge=5m` (`P=0.280` at `R=0.218`), `(200,3)` (`P=0.213` at `R=0.213`), `static` (`P=0.242` at `R=0.229`), `all` (`P=0.219` at `R=0.218`) |
| Precision @ Recall = 0.30 / 0.40 | Reported on PR curve | **n/a** (`max recall = 0.1745` in main config; `0.2569` at `merge=5m`) | — |

See [fig_main_pr_success.png](fig_main_pr_success.png) and [full_summary_seeds0_4.yaml](full_summary_seeds0_4.yaml).

---

## 2. Runtime Breakdown (Table I Comparison, `OMP_NUM_THREADS=1`)

Measured on **Intel(R) Core(TM) Ultra 7 155H** across 30 sampled query windows (`OMP_NUM_THREADS=1`, single-frame incremental blob extraction + 30-frame window matching/back-end):

| Stage | Paper Table I (C++, multi-view) | Ours (Python/NumPy, `OMP_NUM_THREADS=1`) |
|---|---|---|
| Blob extraction (1 frame) | Real-time (~tens of ms incl. CNN / blob step) | **300.95 ± 62.23 ms** |
| Construction of `G_q` | Few ms | **47.87 ± 16.40 ms** |
| Random-walk generation (`n=200, m=4`) | ~10–30 ms | **117.43 ± 62.99 ms** |
| Descriptor matching (`DbIndex`) | Few ms | **277.82 ± 144.45 ms** |
| Geometric back-end (Stage A: 1000-iter RANSAC + GN) | ~10–50 ms | **373.22 ± 40.62 ms** |
| **Total** | **< 200 ms** | **1117.28 ms** |

See [table1_timing.yaml](table1_timing.yaml). Our pure-Python loops (RANSAC SVD loop, inverted-index dict accumulation, OpenCV 8-class closing on 760×1280) are ~5–10× slower than C++ in the paper, as expected for an uncompiled Python implementation.

---

## 3. Ablation Trends (Fig. 6a, 6b, 6c, 6e, `stride=2`, `N=436` windows)

| Ablation | Settings & Measured `Succ@20m` | Paper Trend Match? |
|---|---|---|
| **Fig. 6a: Descriptor `(n, m)`** ([ablation_6a_nm.csv](ablation_6a_nm.csv), [fig6a_descriptor_nm.png](fig6a_descriptor_nm.png)) | `(200,3): 21.33%`, `(200,4): 19.72%`, `(200,5): 12.84%`, `(500,3): 11.47%`, `(500,5): 18.12%` | **Partial**: shorter walks (`m=3`) generalize better under cross-viewpoint graph differences (`Omni_F` vs. `Omni_B`), whereas `n=500, m=3` saturates low-degree vertices (`score → 1.0` false ties) |
| **Fig. 6b: Query length** ([ablation_6b_query_len.csv](ablation_6b_query_len.csv), [fig6b_query_length.png](fig6b_query_length.png)) | `L=15: 16.44%`, `L=30: 19.72%` | **Yes**: longer 30-frame query submaps improve localization over 15-frame windows |
| **Fig. 6c: Merge distance** ([ablation_6c_merge_dist.csv](ablation_6c_merge_dist.csv), [fig6c_merge_dist.png](fig6c_merge_dist.png)) | `5 m: 25.69% (V_db=2494)`, `10 m: 19.72% (V_db=1178)`, `20 m: 8.03% (V_db=468)` | **Yes**: finer landmark merging (`5 m`) preserves spatial geometry and substantially outperforms `10 m` and `20 m` |
| **Fig. 6e: Class groups** ([ablation_6e_classes.csv](ablation_6e_classes.csv), [fig6e_class_groups.png](fig6e_class_groups.png)) | `static: 24.08% (V_db=1068)`, `dynamic (Car): 0.23% (V_db=142)`, `all: 21.79% (V_db=1210)` | **Yes**: static classes perform best, dynamic-only fails completely (`0.23%`), and adding dynamic `Car` vertices slightly degrades `static` (`24.08% → 21.79%`) |

---

## 4. Honest Discussion: Where We Match, Where We Differ, and Failure Cases

### Where We Match
- **Relative ablation physics**: Longer query windows (`30 > 15`), finer landmark granularity (`5 m > 10 m > 20 m`), and filtering out dynamic objects (`static > all >> dynamic`) all reproduce the qualitative trends of X-View Sec. IV-D.
- **Oracle & synthetic verification**: When given ground-truth correspondences (`tests/test_phase4.py`), Stage A and Stage B recover poses to `< 0.1 m` (`100%` success), confirming the geometry, conventions (`P = -I_3, depth_mode = z`), and SE(3) back-end are bug-free.

### Why Our Absolute Success Rate (`17.45%`) Differs from the Paper (`85%`)
1. **Per-frame centroid merging vs. multi-view voxel/object clustering (`merge_dist_m = 10.0 m`)**:
   - In `configs/default.yaml`, `blobs.max_depth_m = null` keeps distant blobs up to 100 m whose 3-D median centroids shift across frames, and `merge_dist_m = 10.0 m` over-merges distinct buildings/sidewalks along a street (`V_db = 1178` over 970 m, vs. `V_db = 2494` at `5 m` which jumped `Succ@20m` from `19.72%` to `25.69%`).
   - Also, `Omni_F` and `Omni_B` view the same street from opposite directions (180° apart): large planar classes (`Building`, `Road`, `Sidewalk`) produce connected-component medians at different 3-D locations on the two passes, shifting vertex positions by several metres and altering graph connectivity.
2. **High false-match aliasing in `top_k = 5` (`17.45%` vs. `13.69%` raw vertex top-1)**:
   - Urban SYNTHIA blocks repeat similar motifs (`Road`–`Sidewalk`–`Building`–`Pole`). As seen in `matching_score_histograms.png`, low-degree boundary vertices with few unique walks achieve `score ≈ 1.0` against unrelated low-degree vertices elsewhere in the city.
   - Because `top_k = 5` supplies ~260–330 candidate pairs per 55-vertex query (`~85–90%` outliers) and `inlier_thresh_m = 5.0 m` is wide, 3-point RANSAC frequently finds an accidental consensus of `6–11` false pairs within `5 m` (`s ≈ 2.4–3.4 m`, `loc_error ≈ 30–130 m` as observed in `sanity_review.txt`), explaining why almost all windows are "accepted" (`99.7%`) with low precision (`~17.5%`).
3. **Stage A vs. full paper configuration**:
   - Our default run uses Stage A (3-point RANSAC + SE(3) Gauss-Newton) with `inlier_thresh_m = 5.0 m` and `merge_dist_m = 10.0 m`; the paper's evaluation setup differs in graph segmentation/clustering parameters, descriptor filtering, and back-end outlier rejection.

### Observed Failure Cases (from [sanity_review.txt](sanity_review.txt))
- **Repeating urban street motifs (similar sub-graphs at different places)**: Query `j=52` (`56` vertices, `268` matches) found `n_inliers=8` with tight residual `s = 2.39 m`, yet localized `97.52 m` away from ground truth; `j=770` (`68` vertices, `330` matches) found `n_inliers=4` with `s = 2.11 m` at `132.98 m` error.
- **Viewpoint-induced centroid shift**: Query `j=184` found `6` inliers (`s = 2.83 m`) near the right corridor (`28.95 m` error — just outside the 20 m threshold).

---

## 5. Deviations & Key Assumptions Summary

Tracked in [docs/deviations.md](../docs/deviations.md) and [docs/assumptions.md](../docs/assumptions.md):
- **D1**: Explicit `np.random.default_rng(seed)` passed everywhere instead of global `np.random` state.
- **D2**: Applied empirical pose convention fix `P = -I_3` (`cam_to_world = pose @ blkdiag(P, 1)`) to correct SYNTHIA's `det(R) ≈ -1` mirroring.
- **D3**: Manually confirmed `-x-y-z_z` over `-x-y-z_range` after 3× ratio check tied on 0.5 m voxel quantization (temporal error 0.64% vs. 1.15% and orthogonal walls).
- **Ablation stride**: Main 5-seed evaluation ran at `stride=1` (`872` windows/seed); Phase 5 ablations ran at `stride=2` (`436` windows/setting) for tractability.
- **Fig. 6e class lists (A17)**: Used `static = [2,3,4,5,6,7,9]`, `dynamic = [8]` (Car only), `all = [2,3,4,5,6,7,8,9]` as specified for the ablation.
