# Verified Phase 2B Optimization Baseline (`baseline-v1` / `audit/phase2a-fix`)

Use this document as the immutable quantitative baseline before making any Phase 2B runtime or algorithmic changes.

## 1. Canonical Accuracy & Equivalence Gate (`baseline-v1`, `kept_ids=[2,3,4,5,6,7,8,9]`, `V_db=1210`, `E_db=9102`)

- **Entry point**: `xview.pipeline.run_evaluation` (`stride=1`, `872` windows/seed, `seeds 0..4`, `40/40` `pytest` passing).
- **Determinism**: Bit-exact (`0.0` diff across all `872` `error_m`, `s`, `n_inliers`, and `872x4x4` `T_db_cam_j`) under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`.
- **5-seed (`0..4`) Canonical Numbers (sample std `ddof=1`)**:
  - Unfiltered `Acc@20m`: **`22.71% ± 1.61%`** (median error `59.52 ± 2.88 m`)
  - `n_inliers` `P@R=0.20` (`over_correct`): **`87.21% ± 4.58%`** (discrete achieved recall `24.45%`, `6.44%` queries accepted)
  - `n_inliers` PR AUC: **`0.6347 ± 0.0257`** (`(0,1)`-anchored) / **`0.6288 ± 0.0260`** (`pr_curve_inliers` discrete)
  - `-s` (`RMS_inliers`) PR AUC: **`0.1952 ± 0.0189`** (unique-threshold `q2a`) / **`0.0444 ± 0.0082`** (`default.yaml` `t_c_grid`)
- **Strict Parity Gate for Pure Runtime Optimizations**: When optimizing existing stages without algorithmic changes, `canonical_seed_0..4.csv` per-query `error_m`, `s`, `n_inliers`, `n_q_vertices`, `n_matches` must remain bit-exact (or `max|Δerror_m| < 1e-9 m` for floating-point reassociations with `0` changed `Acc@20m` or `n_inliers`).

## 2. Sensitivity Reference (`Part C`, 5 Seeds, Runtime Overrides Only)

- `inlier_thresh_m`: `5 m` (`Acc@20m=22.71%`, `inl PR AUC=0.6347`), `10 m` (`25.67%`, `0.5927`), `15 m` (`25.28%`, `0.5455`), `20 m` (`23.88%`, `0.4838`).
- `min_blob_px`: `500` (`V_db=1210`, `mean V_q=63.5`, `Acc@20m=22.71%`, `inl PR AUC=0.6347`), `1000` (`V_db=1032`, `mean V_q=52.8`, `Acc@20m=32.43%`, `inl PR AUC=0.7469`), `2000` (`V_db=914`, `mean V_q=43.8`, `Acc@20m=34.82%`, `inl PR AUC=0.6928`).

## 3. Single-Thread Runtime Baseline & Ranked Optimization Targets (`timing_baseline_v2.json`)

- **Benchmark Protocol**: Always run with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0` and `--pin-cpu 0 --skip-recomputed` (preferably on AC power!) so P-core affinity holds and back-to-back total repeatability stays **`0.57%`** (`< 5%`).
- **Current Stage A Cached Total**: **`503.48 ms/query`** (vs. paper Table I `371.30 ms`). Ranked bottlenecks:
  1. **`extract_blobs` 1-frame (`179.66 ms`, `35.7%`)**: dominated by the per-component Python `np.median(pts_cam[px_mask], axis=0)` loop (`110.40 ms`, `61%` of blob time) slicing full `(760, 1280, 3)` masks instead of bounding-box (`cv2.CC_STAT_LEFT/TOP/WIDTH/HEIGHT`) ROI crops + `backproject` (`26.88 ms`, redundant trig/grid work per frame when depth only needs valid pixels or precomputed unit ray map!). *Also cuts uncached `(b1) 30f recomputed` (`7181 ms`) by the same factor!*
  2. **`Stage A back-end` (`131.52 ms`, `26.1%`)**: `1000`-iteration Python-looped 3-point Kabsch/Umeyama RANSAC (`src/xview/backend.py`) — prime target for batched numpy `1000 x 3 x 3` vectorized SVD/horn scoring (preserving exact RNG draws or vectorized draw indices!).
  3. **`Descriptor matching` (`108.51 ms`, `21.6%`)**: Python dict/set inverted-index loops in `src/xview/matching.py` — vectorize sparse hit accumulation / binary matrix dot product.
  4. **`Random-walk descriptors` (`56.18 ms`, `11.2%`)**: scalar Python loops per walk step in `src/xview/descriptors.py`.
  5. **`G_q` 30-frame cached (`27.59 ms`, `5.5%`)**: `vertex merging` (`17.22 ms`, `64%`) repeatedly filters `same_cls_ids` and `np.vstack`s inside Python loops (`src/xview/graph.py`); also note sliding-window reuse across consecutive queries.
  6. **`Stage B pose-graph` (`8136.92 ms` unsoaked / `15288.03 ms` soaked, ~42–52x slower than Stage A)**: numeric finite-difference Jacobian in `scipy.optimize.least_squares` (`src/xview/backend.py:pose_graph_optimize`) without analytical SE(3) Jacobian.
