# X-View Reproduction Read-Only Audit Bundle

---

# Step 2 — Effective Configuration (`reports/full_seed_*.csv`)

## 1. Full Contents of `configs/default.yaml`

```yaml
# ============================================================
# X-View reproduction – default configuration
# Every tunable used anywhere in the codebase lives here.
# See docs/assumptions.md for rationale behind each choice.
# ============================================================

# --- Dataset ---
dataset:
  name: "SYNTHIA-SEQS-04-SUMMER"
  root: "data/synthia/SYNTHIA-SEQS-04-SUMMER"
  cameras: ["Omni_F", "Omni_B"]
  num_frames: 901                       # 000000 .. 000900
  image_height: 760
  image_width: 1280

# --- Semantic classes ---
# X-View Table I: 8 kept classes after merging.
# Original SYNTHIA IDs -> X-View class index (0-based).
classes:
  kept_ids: [2, 3, 4, 5, 6, 7, 8, 15]  # Building, Road, Sidewalk, Fence, Vegetation, Pole, Car, Traffic-light
  names: ["Building", "Road", "Sidewalk", "Fence", "Vegetation", "Pole", "Car", "Traffic-light"]
  void_ids: [0, 1, 9, 10, 11, 12]      # Void, Sky, Traffic-sign, Pedestrian, Bicycle, Lane-marking
  # Mapping: original_id -> 0-based kept index; unmapped -> 255 (void)

# --- Depth ---
depth:
  scale: 0.01       # raw uint16 value * scale = metres
  max_m: 100.0      # clip depth beyond this (metres)

# --- Geometry / back-projection ---
geometry:
  depth_mode: "z"   # 'z' or 'range'; discovered by Phase 1 script

# --- Convention discovery (scripts/discover_conventions.py) ---
convention_discovery:
  n_sample_frames: 30
  frame_gap_temporal: 3           # compare frame k with k + gap
  static_classes: [2, 3, 4, 5, 6, 7]  # Building, Road, Sidewalk, Fence, Vegetation, Pole
  max_pixels_per_frame: 5000      # max subsampled static pixels per frame
  subsample_seed: 0               # RNG seed for pixel subsampling
  min_depth_m: 0.5                # minimum valid projected/observed depth (m)
  min_frame_pixels: 50            # minimum static pixels required to use a frame
  cross_cam_max_depth_m: 15.0
  cross_cam_voxel_size_m: 0.5
  cross_cam_db_max_depth_m: 25.0
  cross_cam_db_frame_window: [40, 5]  # frames j-40 .. j-5
  min_winner_ratio: 3.0           # winner must be >= 3x better in both metrics
  seed: 42

# --- Blob extraction (Sec III-B) ---
blobs:
  morph_kernel_px: 4              # Sec III-B: 4 px elliptical dilate-then-erode kernel
  connectivity: 8                 # Sec III-B: 8-connected components
  min_blob_px: 500                # Assumption A6: minimum blob area in pixels
  max_depth_m: null               # Assumption A5: no extra blob cap beyond valid depth

# --- Graph construction (Sec III-B) ---
graph:
  merge_dist_m: 10.0              # Assumption A8: same-class vertex merge radius (metres)
  edge_radius_m: 20.0             # Assumption A10: spatial edge connection radius (metres)
  query_window_frames: 30         # Sec IV / Task 4: frames per query submap window (j-29..j)
  query_window_stride: 1          # Full evaluation stride (872 windows/seed)
  db_viz_num_frames: 150          # Number of frames for Fig. 3-style G_db stretch plot

# --- Descriptors (Sec III-C) ---
descriptors:
  n_walks: 200                    # Sec III-C: number of random walks per vertex
  walk_length: 4                  # Sec III-C: walk length m
  no_backtrack: true              # Sec III-C: disallow immediate return unless dead end
  exclude_dup: true               # Sec III-C: keep distinct vertex paths only
  max_attempts_mult: 5            # Stop after 5*n attempts when exclude_dup=true
  encode_base: 128                # Lossless base for int64 row codes (class IDs 0..127)
  seed: 42                        # Explicit RNG seed

# --- Matching (Sec III-D) ---
matching:
  top_k: 5                        # Assumption A13: top-k DB matches per query vertex
  diag_num_windows: 100           # Number of query windows for diagnose_matching.py
  diag_correct_radius_m: 20.0     # Scoring threshold for correct vertex match (metres)
  diag_sweep:                     # (n, m) pairs swept by diagnose_matching.py
    - [200, 3]
    - [200, 4]
    - [200, 5]
    - [500, 3]
    - [500, 5]

# --- Pipeline ---
pipeline:
  db_camera: "Omni_F"
  query_camera: "Omni_B"
  seed: 42

# --- Back-end (Sec III-E) ---
backend:
  mode: "stage_a"                 # "stage_a" (RANSAC + GN) or "stage_b" (pose-graph)
  ransac_iters: 1000              # Assumption A14: RANSAC 3-point iterations
  inlier_thresh_m: 5.0            # Assumption A15: inlier distance threshold (metres)
  gn_max_iters: 20                # Max Gauss-Newton refinement iterations
  gn_tol: 1.0e-6                  # Gauss-Newton step convergence tolerance
  gn_damping: 1.0e-9              # Small diagonal damping for normal equations
  stage_b_w_match: 1.0            # Stage B weight: vertex matching residuals (1/m)
  stage_b_w_odom_trans: 5.0       # Stage B weight: odometry translation residuals (1/m)
  stage_b_w_odom_rot: 10.0        # Stage B weight: odometry rotation residuals (1/rad)
  stage_b_w_obs: 1.0              # Stage B weight: robot-to-vertex observations (1/m)
  stage_b_max_nfev: 50            # Max least-squares evaluations for Stage B

# --- Evaluation (Sec IV-C) ---
evaluation:
  loc_thresh_m: 20.0              # Sec IV-C: default localization threshold t_L (metres)
  distance_thresholds_m: [5, 10, 15, 20]  # Sec IV-C success curve thresholds (metres)
  success_grid_m: [2, 5, 10, 15, 20, 25, 30, 40, 50]  # Fine success curve grid (metres)
  t_c_grid: [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.5, 10.0, 15.0]  # Residual threshold grid (m)
  recall_levels: [0.2, 0.3, 0.4]  # Recall levels for precision@recall table
  full_run_seeds: [0, 1, 2, 3, 4] # Seeds for 5-seed full evaluation
  timing_num_queries: 30          # Queries used for OMP_NUM_THREADS=1 Table I timing benchmark
  sanity_num_queries: 3           # Random queries for Phase 5 sanity review
  sanity_seed: 2026               # Seed for selecting sanity review queries

# --- Ablations (Fig 6, Sec IV-D) ---
ablations:
  stride: 2                       # Stride 2 (436 windows) for ablations; full run uses stride 1
  nm_pairs:                       # Fig 6a: (n_walks, walk_length)
    - [200, 3]
    - [200, 4]
    - [200, 5]
    - [500, 3]
    - [500, 5]
  query_lengths: [15, 30]         # Fig 6b: query window sizes (frames)
  merge_dists_m: [5.0, 10.0, 20.0]  # Fig 6c: vertex merge thresholds (metres)
  class_groups:                   # Fig 6e: semantic class subsets (Assumption A17)
    static: [2, 3, 4, 5, 6, 7, 9]
    dynamic: [8]
    all: [2, 3, 4, 5, 6, 7, 8, 9]
```

## 2. Effective Values Used by the MAIN 5-Seed Run (`reports/full_seed_0.csv` .. `full_seed_4.csv`)

Traced through `scripts/run_phase5.py:529-580`, `scripts/run_phase5.py:105-150`, and `src/xview/pipeline.py:228-430`:

- **CLI defaults (`scripts/run_phase5.py:532-565`)**:
  - `--stage = "all"` (`scripts/run_phase5.py:535`)
  - `--root = "<repo>/data/synthia/SYNTHIA-SEQS-04-SUMMER"` (`scripts/run_phase5.py:541`; passed directly to `SynthiaSeq(root, ...)`, overriding `cfg["dataset"]["root"]` unless unchanged, though equal by default)
  - `--config = "<repo>/configs/default.yaml"` (`scripts/run_phase5.py:546`)
  - `--conventions = "<repo>/configs/conventions.yaml"` (`scripts/run_phase5.py:551`) -> sets `conv.depth_mode = "z"` and `conv.P = -I_3` (`configs/conventions.yaml:2-6`).
- **Dataset & Depth (`configs/default.yaml:9-28`, `scripts/run_phase5.py:563-564`)**:
  - `db_camera = "Omni_F"`, `query_camera = "Omni_B"` (`901` frames, `0..900`, `760 x 1280`).
  - `depth.scale = 0.01`, `depth.max_m = 100.0` (depth values `0` or `> 100.0` become `NaN` in `SynthiaSeq.depth_m`, `src/xview/dataset.py:194-196`).
- **Classes & Blobs (`configs/default.yaml:20,52-55`, `src/xview/pipeline.py:275,297-298,328`)**:
  - `classes.kept_ids = [2, 3, 4, 5, 6, 7, 8, 15]` (via `filter_blob_cache(seq_cache.*, blob_cfg.kept_class_ids)`).
  - `blobs`: `morph_kernel_px = 4`, `connectivity = 8`, `min_blob_px = 500`, `max_depth_m = null`.
- **Graph (`configs/default.yaml:59-62`, `src/xview/pipeline.py:276,281-282,318-323`)**:
  - `merge_dist_m = 10.0`, `edge_radius_m = 20.0`, `query_window_frames = 30`, `query_window_stride = 1` (yields `872` windows `j = 29..900`, covering `[j-29 .. j]`, with `max_queries = None`).
- **Descriptors & Matching (`configs/default.yaml:67-77`, `scripts/run_phase5.py:122`, `src/xview/pipeline.py:277-278,290,305-314,379-391`)**:
  - `n_walks = 200`, `walk_length = 4`, `no_backtrack = true`, `exclude_dup = true`, `max_attempts_mult = 5`, `encode_base = 128`.
  - **Code override**: `descriptors.seed` is overwritten per run with `seed` in `[0, 1, 2, 3, 4]` (`scripts/run_phase5.py:106,120,122`), overriding `42` in `configs/default.yaml:73`.
  - `matching.top_k = 5`.
- **Pipeline & Back-end (`configs/default.yaml:89-105`, `scripts/run_phase5.py:123,126-128`, `src/xview/pipeline.py:279,291-292,348-355,396`)**:
  - **Code override**: `pipeline.seed` is overwritten per run with `seed` in `[0, 1, 2, 3, 4]` (`scripts/run_phase5.py:123`), overriding `42` in `configs/default.yaml:91` (so `rng_desc` and `rng_backend` receive the same seed).
  - `oracle = False`, `backend_fn = None` (default arguments in `src/xview/pipeline.py:234-238` not overridden by `scripts/run_phase5.py:126-128`).
  - `seq_cache = cache`, `measure_blob_time = False` (`scripts/run_phase5.py:127`) -> `t_blob_ms = 0.0` is written for every row of `reports/full_seed_*.csv` (`src/xview/pipeline.py:348-355`).
  - `ransac_iters = 1000`, `inlier_thresh_m = 5.0`, `gn_max_iters = 20`, `gn_tol = 1.0e-6`, `gn_damping = 1.0e-9`. (Note `backend.mode` in `configs/default.yaml:95` is `"stage_a"`, though `run_evaluation` never reads `cfg["backend"]["mode"]` directly — it uses `localize_query_stage_a` whenever `backend_fn is None`.)
- **Evaluation (`configs/default.yaml:109-114`, `scripts/run_phase5.py:107-110,124`)**:
  - `loc_thresh_m = 20.0`, `t_c_grid = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.5, 10.0, 15.0]`, `recall_levels = [0.2, 0.3, 0.4]`.
  - **Code override**: `run_cfg["evaluation"]["distance_thresholds_m"]` is overwritten with `evaluation.success_grid_m` = `[2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]` (`scripts/run_phase5.py:109,124`), overriding `[5, 10, 15, 20]` in `configs/default.yaml:110`.

## 3. Back-end Stage Proof

Stage A (3-point RANSAC + SE(3) Gauss-Newton refinement on a single rigid transform `T_db_q`) produced `reports/full_seed_*.csv`: `scripts/run_phase5.py:126-130` calls `run_evaluation` with `backend_fn` omitted (default `None` at `src/xview/pipeline.py:234-237`), and `src/xview/pipeline.py:292,396` selects and calls `localize_query_stage_a` (matching `backend.mode: "stage_a"` at `configs/default.yaml:95`).

---

# Step 3 — Audit Answers with Evidence

## 1. Detailed Q&A Table

| Question | Answer | `file:line` |
|---|---|---|
| **A. Similarity score**: exact formula | `score(q, d) = sum_code min(cnt_q(code), cnt_db(code)) / n_valid_q`, where `cnt_q(code)` and `cnt_db(code)` are multiplicities of non-negative encoded walk row `code` in query vertex `q` and DB vertex `d`. | `src/xview/matching.py:173-186,196` |
| **A. Similarity score**: denominator | `n_valid_q`: actual number of non-padded query walk rows (`row_codes >= 0`) for query vertex `q` (NOT nominal `n`, and NOT `n_valid_db`). If `n_valid_q == 0`, vertex `q` produces no matches. | `src/xview/matching.py:173-176,196` |
| **A. Similarity score**: set vs multiset counting | **Multiset** counting: `np.unique(valid, return_counts=True)` records multiplicities in both `DbIndex.build` and `match`, and intersection accumulates `min(cnt_q, cnt_db)`. Verified identically by `brute_force_match`. | `src/xview/matching.py:92-94,179,186`; `src/xview/matching.py:254-292` |
| **A. Similarity score**: handling of `-1` padding | Unfilled descriptor rows filled with `-1` (`desc[..., 0] < 0`) are encoded as `-1` by `encode_rows` and filtered out (`row_codes >= 0`) in both indexing and matching. | `src/xview/descriptors.py:175,290,302`; `src/xview/matching.py:89,173` |
| **A. Similarity score**: same-class requirement | Strictly enforced: `q_seed_cls = int(query_desc[q, 0, 0])`, and only DB vertices with `int(db_cls[db_v]) == q_seed_cls` are accumulated. | `src/xview/matching.py:178,185` |
| **A. Similarity score**: deterministic tie-breaking | Candidates with `shared_counts[db_v] > 0` are sorted by `(-shared, db_v)`: highest shared row count first, ties broken deterministically by lowest DB vertex index `db_v`. | `src/xview/matching.py:192` |
| **A. Similarity score**: minimum score threshold | No numerical cutoff beyond strict positivity (`shared > 0`, because `shared_counts` only stores entries incremented by `min(cnt_q, cnt_db) >= 1` and skips `if not shared_counts`). | `src/xview/matching.py:182-189,196` |
| **B. Descriptors**: how walks are sampled | If `m == 1`, row 0 (or all rows if `exclude_dup=False`) gets seed class `class_i8[v]`. For `m > 1`: step 1 draws uniformly from `neighbors[v]` (sorted list); steps `2..m-1` draw uniformly from `no_bt_map[cur][prev]` (`no_backtrack=True`) or `neighbors[cur]` (`no_backtrack=False`) using pre-sampled `rng.random(max_attempts * (m - 1))`. (`_sample_single_walk` at `L81-130` is unused dead code.) | `src/xview/descriptors.py:81-130,183-240` |
| **B. Descriptors**: RNG plumbing | Explicit `rng: np.random.Generator` passed into `random_walk_descriptors`. In `run_evaluation`, one `rng_desc = np.random.default_rng(desc_cfg.seed)` is drawn sequentially for `G_db` then all query windows `j` in order. In main 5-seed run, `descriptors.seed` = `seed` (`0..4`). | `src/xview/descriptors.py:137,213`; `src/xview/pipeline.py:290,309,383`; `scripts/run_phase5.py:122` |
| **B. Descriptors**: dead-end / degree-1 handling | Isolated start vertices (`m > 1` and `not neighbors[v]`) stay all `-1`. Under `no_backtrack=True`, vertices with `len(nbrs) <= 1` have `no_bt_map` allowing return to their sole neighbour `p` (`{p: nbrs}`), so walks bounce rather than terminating mid-walk. A mid-walk `deg == 0` guard triggers `dead = True` -> `if dead: break` (which would exit the outer `max_attempts` loop early; unreachable on undirected graphs after step 1). | `src/xview/descriptors.py:188-195,203-204,233-243` |
| **B. Descriptors**: `exclude_dup`, padding, and encoding overflow | `exclude_dup=True` deduplicates on **vertex-ID** tuple `tuple(path)` (distinct vertex paths with identical class-ID sequences are BOTH kept) for up to `max_attempts = max_attempts_mult * n` (`5 * 200 = 1000`); unfilled rows stay `-1`. `encode_rows` encodes `m` `int8` digits in base `128`, raising `ValueError` if `base ** m > int64.max` (overflows for `m >= 10` at base `128`). | `src/xview/descriptors.py:175,199,245-252,285-296`; `configs/default.yaml:67-72` |
| **C. Top-k**: `k` in main run & duplicate `(q, db)` pairs | `top_k = 5` in main run. Within a single query vertex `q`, `shared_counts` is keyed by unique `db_v`, so duplicate `(q, db)` pairs cannot occur; across different `q`, multiple query vertices may match the same `db_v`. | `configs/default.yaml:77`; `src/xview/matching.py:182,192`; `src/xview/pipeline.py:278,391` |
| **D. RANSAC**: minimal sample, iters, threshold | Minimal sample size = `3`; `ransac_iters = 1000`; `inlier_thresh_m = 5.0` m, tested via Euclidean distance `res <= thresh` where `res = ||T_cand p_q - p_db||_2`. | `configs/default.yaml:96-97`; `src/xview/backend.py:271-275,289-292` |
| **D. RANSAC**: candidate validity, scoring, tie-break & refit | Skips triplets with duplicate correspondence indices, duplicate `q_idx`, duplicate `db_idx`, or collinear query triangle `||cross|| < 1e-8`; skips candidates with `count < 3`. Best model maximizes `(count, -rms)` where `rms = sqrt(mean(res[mask]**2))`. After loop, refits `fit_rigid_umeyama` on `best_mask`; if `mask_refit` (`<= 5.0` m) has count `>= best_count`, refits Umeyama a second time on `mask_refit`. | `src/xview/backend.py:276-318` |
| **D. RANSAC**: `det(R) = +1` and `< 3` pairs/inliers failure return | `fit_rigid_umeyama` enforces proper rotation (`d = 1.0 if det(U @ Vt) >= 0.0 else -1.0`, `det(R) = +1`). If input pairs `M < 3` or `best_count < 3`, returns `(I_4, zeros(M, dtype=bool), inf)`. | `src/xview/backend.py:188-191,260-261,304-305` |
| **E. Gauss-Newton**: parameterization, loss, solver, initialization | Right-multiplicative `SE(3)` tangent update `R_try = R @ _so3_exp(dtheta)`, `t_try = t + dt`, minimizing unweighted L2 squared residual `sum_{i in inliers} ||R p_q[i] + t - p_db[i]||^2` (no robust loss). Initialized with `R = SO3_proj(T_init[:3,:3])` and `t = mean(P_db, axis=0)` (note: overwrites `T_init[:3, 3]`, discarding `-R @ mean(P_q)` until GN iterates). Runs up to `gn_max_iters = 20`, solves `(H + 1e-9 * I_6) dx = -g`, stops if `||dx|| < 1e-6`, with 10-step backtracking line search (`alpha *= 0.5`, `new_cost <= cur_cost + 1e-12`). Output pose is `T_db_cam_j = T_db_q @ T_local_cam_j`. | `configs/default.yaml:98-100`; `src/xview/backend.py:334-425,464-478` |
| **F. Definition of `s`**: exact value & monotonicity | `s` in `reports/full_seed_*.csv` is the final 3D RMS correspondence residual (in metres) over the RANSAC consensus inliers **after** Gauss-Newton refinement: `s = sqrt(sum_i ||R p_q[i] + t - p_db[i]||^2 / K_pts)`, or `inf` if `< 3` RANSAC inliers. Smaller `s` indicates tighter geometric fit / higher confidence (accepted iff `isfinite(s) and s <= t_c`), NOT an inlier count or similarity score. | `src/xview/backend.py:359,424,464-477`; `src/xview/pipeline.py:410`; `src/xview/metrics.py:153` |
| **G. Metrics**: `loc_error`, `is_correct`, `pr_curve`, `success_curve` | `loc_error = ||T_est[:3, 3] - T_gt[:3, 3]||_2` (3D translation norm in metres; rotation ignored). `is_correct = (error <= 20.0)`. `pr_curve` sweeps `t_c_grid = [0.25, ..., 15.0]`: `accepted = isfinite(s) & (s <= t_c)`, `precision = TP / n_acc` (`1.0` if `n_acc == 0`), `recall = TP / N` (`N = total queries`). `precision_at_recall` takes `max(precision[recall >= r])`. `success_curve` computes `mean(accepted & (errors <= d))` with `accepted = isfinite(s)` (all queries with `n_inliers >= 3`) — no automatic operating point is selected. | `configs/default.yaml:109-113`; `src/xview/metrics.py:91,108,152-158,193-195,225-230`; `src/xview/pipeline.py:423-429` |
| **H. Graph construction**: morphology, depth, centroid, merge, edges, window | `cv2.getStructuringElement(MORPH_ELLIPSE, (4, 4))`, `dilate` then `erode`, 8-connected components, drop `area_px < 500`. Depth scaled by `0.01`, `0` or `> 100.0` m set to `NaN` on load (`blobs.max_depth_m = null`). Blob centre = per-axis 3D `np.median` of finite-depth pixels in camera frame (`depth_mode="z"`). `SemanticGraph` merges same-class vertices within Euclidean `10.0` m keeping **first-observation** position (no centroid averaging). Undirected edges connect pairs within `20.0` m among current-frame vertices and `cur_vids x prev_frame_vids`. Query windows span `[j - 29 .. j]` (`30` frames, `stride = 1`, `j = 29..900`) in frame `j - 29`'s local frame. | `configs/default.yaml:27-28,52-62`; `src/xview/dataset.py:194-196`; `src/xview/blobs.py:149-191`; `src/xview/graph.py:246-298,394-417`; `src/xview/pipeline.py:164-173,318-323` |
| **I. Dynamic classes**: handling in main run vs Fig. 6e | Main run keeps 8 classes `[2, 3, 4, 5, 6, 7, 8, 15]` (drops `Pedestrian=10`, `Bicycle=11`); `Car (8)` is kept and treated identically to static classes in blob extraction, graph building, walks, matching, and RANSAC/GN (no weighting or filtering). Only Fig. 6e ablation evaluates `static: [2,3,4,5,6,7,9]`, `dynamic: [8]`, `all: [2,3,4,5,6,7,8,9]` (note Traffic-sign `9` replaces Traffic-light `15` in Fig. 6e per config). | `configs/default.yaml:20-22,130-133`; `src/xview/dataset.py:42-48`; `scripts/run_phase5.py:79-85,414-427` |
| **J. Instance IDs**: whether used | **Unused**: `SynthiaSeq.labels` extracts `instance_id` (BGR channel 1), but every caller (`build_db_graph`, `build_query_graph`, `build_sequence_cache`, `_preextract_blobs_for_frames`, `run_evaluation`, `run_timing_single_thread`) unpacks `cid, _ = ...` and ignores it. | `src/xview/dataset.py:248-250`; `src/xview/graph.py:340,411`; `src/xview/pipeline.py:104,116,188,349`; `scripts/run_phase5.py:253` |
| **K. Pose / frame leakage check**: exact trace of `seq_F` and `seq_B` poses | **No DB-frame leakage on query path**: `seq_F` poses build `G_db` once in world frame (`poses_f[fid] @ P4`). Query graph `G_q` computes `T_local_world = invert(poses_b[win_ids[0]] @ P4)` and transforms each window frame via `T_local_world @ (poses_b[fid] @ P4)` (drift-free relative odometry starting at `I_4` for `j - 29`); `G_q`, descriptors, `match`, and `localize_query_stage_a` never receive `poses_b` or world coordinates. `T_world_first = poses_b[first] @ P4` is computed unconditionally at `pipeline.py:366` but only read if `oracle=True` (`pipeline.py:369-375`; main run has `oracle=False`). `poses_b[j] @ P4` is used after back-end estimation solely inside `loc_error(est.T_db_cam_j, T_gt_db_cam_j)`. | `src/xview/pipeline.py:149,168-172,365-404`; `src/xview/graph.py:343,403-417` |
| **L. Magic numbers (>1 or <0 not from config)** | See Section 2 below for the complete audit across `src/xview/*.py` and `scripts/*.py` (separating algorithmic/domain constants from structural matrix/axis dimensions). | `src/xview/*.py`; `scripts/*.py` |

## 2. Complete Inventory of Hardcoded Numeric Literals (`> 1` or `< 0`, Not Loaded from Config)

*(Structural tensor/matrix/array dimensions like `2`, `3`, `4`, `6`, `16`, axis indices `-1`, and percentage scale `100`/`100.0` are distinguished from domain/algorithmic constants.)*

### `src/xview/*.py`
- **`src/xview/dataset.py`**:
  - `L27-38`: `SYNTHIA_CLASS_IDS` keys `{2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15}` (SYNTHIA specification; class IDs `0..15` also reflected in `L42` `KEPT_CLASS_IDS = [2,3,4,5,6,7,8,15]`).
  - `L45`: `np.full(256, 255, dtype=np.uint8)` (`256`-entry LUT mapping unkept classes to void ID `255`).
  - `L143`: fallback default `max_depth_m: float = 100.0` (overridden by config when `from_dict` / `SynthiaSeq` called with config, note `SynthiaSeq.__init__` also defaults `depth_scale=0.01, max_depth_m=100.0`).
  - `L243,248`: BGR channel index `2` for class ID (channel `1` for instance ID); `L288,292`: `16` floats -> `(4, 4)` pose reshape; `L331,336`: `3` intrinsic values `[f, cx, cy]`.
- **`src/xview/blobs.py`**:
  - `L64-67`: `BlobConfig` dataclass defaults `morph_kernel_px=4`, `connectivity=8`, `min_blob_px=50`, `max_depth_m=100.0` (NOTE: fallback defaults `min_blob_px=50` and `max_depth_m=100.0` differ from `configs/default.yaml:54-55` which sets `500` and `null`; main run loads from config).
  - `L213`: `(3, 3)` check on `P`.
- **`src/xview/graph.py`**:
  - `L44-45`: `GraphConfig` fallback defaults `merge_dist_m=10.0`, `edge_radius_m=20.0`.
  - `L120,133,284,294`: undirected edge halving `// 2`, 3D point shape `3`, axis `-1`.
- **`src/xview/descriptors.py`**:
  - `L48-54,140,257`: `DescriptorConfig` & signature defaults `n_walks=200`, `walk_length=4`, `max_attempts_mult=5`, `encode_base=128`, `seed=42`.
  - `L111,120,175,298,302`: padding/sentinel constant `-1` for unvisited/padded descriptor rows and encoded codes.
  - `L180`: `class_ids > 127` (`int8` max upper bound for descriptor array).
  - `L230`: walk loop starts at step `2` (`for _step in range(2, m)`).
- **`src/xview/matching.py`**:
  - `L37`: `MatchingConfig` fallback default `top_k=5`; `L60,67,210`: fallback default `encode_base=128`.
- **`src/xview/backend.py`**:
  - `L59-68,82-85`: `BackendConfig` fallback defaults (`ransac_iters=1000`, `inlier_thresh_m=5.0`, `gn_max_iters=20`, `stage_b_w_odom_trans=5.0`, `stage_b_w_odom_rot=10.0`, `stage_b_max_nfev=50`, plus `gn_tol=1e-6`, `gn_damping=1e-9` within `(0,1)`).
  - `L179,260,294,304,364,464,554,708`: minimal correspondence / consensus count `3`.
  - `L189,376`: reflection sign correction `-1.0` in SVD Procrustes/SO(3) projection.
  - `L272,275,285,297,320,406,667`: triplet size `3`, line search max steps `10` (`L406`; `alpha *= 0.5`, `1e-12` tolerance at `L412` and `area2 < 1e-8` collinearity threshold at `L286`), rotation/pose dims `2, 3, 4, 6`, trace clamping `[-1.0, 1.0]` and `2.0` in `_so3_log` (`L497-509`).
- **`src/xview/metrics.py`**:
  - `L115`: fallback default `t_L=20.0`; `L91`: slice `[:3, 3]`.
- **`src/xview/pipeline.py`**:
  - `L77,181`: default `progress_every=150` frames for progress logging.
  - `L192,353,362,371,376,388,392,399`: `1000.0` (seconds -> milliseconds conversion), `all_b_ids[-1]` (`-1` index at `L320`).
- **`src/xview/geometry.py`**:
  - `L50-51,68,73,93-95,114-118,134-135,159-164`: standard homogeneous `4x4`, `3x3`, `(u, v)` indices `2, 3, 4, -1`.

### `scripts/*.py`
- **`scripts/check_data.py`**: `L50,54,59,65,76`: hardcoded dataset assertions (`901` frames, `760 x 1280`, sampled frame IDs `[0, 100, 450, 900]` and `range(6)`, translation mismatch assert `< 0.02` at `L100`); `L119,127,135,142,162..176`: visual plot params (`vmin=0, vmax=15`, depth `vmax=50`, `figsize=(24,6)`, `dpi=120`, separator `60`).
- **`scripts/discover_conventions.py`**: `L132-135`: `signs = [-1, 1]` and `3x3` signed permutations; `L462,469,475`: hardcoded minimum projected/valid sample count `10`; `L492,564`: sentinel failure score `999.0`; `L552`: minimum unique voxels `20`; `L580-582`: plotting helper defaults `n_frames=50, max_depth=20.0, max_pixels=2000`; `L631,641,686,733,750,753`: `figsize=(10,10)`, `dpi=150`, `256` LUT, print cadence `8`, banner `80`, top `5` candidates.
- **`scripts/viz_graph.py`**: `L83..184,221`: plot figure sizes (`10,10`), (`8,5`), marker `s=28`, histogram bins `25` (`+2`), `dpi=150`, progress `150`, `all_b_ids[-1]`.
- **`scripts/diagnose_matching.py`**: `L81,250,254,271,274,290,319,375,403,408`: progress `150`, plot dimensions, `21` histogram bin edges (`0..1`), `dpi=150`, index sentinel `-1`, table width `92`.
- **`scripts/run_phase5.py`**: `L57`: `timeout=10` s on `wmic`; `L89`: `progress_every=150`; `L136,350,385,398,411,424`: hardcoded dict key lookup `20.0` (for `Succ@20m` in printed logs and ablation CSVs, bypassing `loc_thresh_m` except fallback at `L136`); `L465`: `all_b_ids[-1]`.
- **`scripts/make_figs.py`**: `L62..147`: figure sizes (`6.2, 4.8`), (`11.5, 4.6`), axis bounds `(-0.02, 1.02)`, `(-0.02, 1.05)`, `105.0`, `dpi=160`, hardcoded reference line `ax2.axvline(20.0, ...)` at `L135`.
- **`scripts/run_eval.py`**: `L118-124`: `100.0` percentage formatting only.

## 3. Suspected Bugs, Discrepancies, and Caveats (Read-Only Observations)

1. **`t_blob_ms = 0.0` in all main 5-seed CSV rows (`src/xview/pipeline.py:348-355`, `scripts/run_phase5.py:127`)**: `run_full_5_seeds` passes `seq_cache=cache, measure_blob_time=False`, so `blob_timings_ms` is empty and `t_blob_ms` is recorded as `0.0` for all 872 rows of `reports/full_seed_*.csv`. Separate timing was moved to `run_timing_single_thread`, which itself averages **1-frame** `blob_ms_mean` and adds it to **30-frame** `graph/desc/match/backend` means without a warm-up (`scripts/run_phase5.py:258-293`), and uses `end_frames` without `measure_blob_time` loop matching `run_evaluation`.
2. **Gauss-Newton discards initial translation `T_init[:3, 3]` (`src/xview/backend.py:378`)**: `refine_gauss_newton` initializes `R` from `T_init[:3, :3]` (`L373-377`), but sets `t = np.mean(P_db, axis=0).copy()` instead of `T_init[:3, 3]` (forgetting `-R @ np.mean(P_q, axis=0)`). When `P_q` centroid is far from zero, the initial cost at `iter=0` is higher than RANSAC's refit cost, relying on subsequent Gauss-Newton steps + backtracking line search to re-converge to the global minimum (still linear in `t` once `R` is close, unless large initial residual causes suboptimal rotation step on iteration 1).
3. **Dead code & early outer loop exit in `src/xview/descriptors.py`**: `_sample_single_walk` (`src/xview/descriptors.py:81-130`) is never called anywhere. In `random_walk_descriptors`, `if dead: break` (`src/xview/descriptors.py:242-243`) breaks out of the outer `max_attempts` loop rather than `continue`-ing to the next walk attempt (unreachable on undirected graphs after step 1 since `cur` always has at least edge `(prev, cur)`, but structurally wrong).
4. **Shared RNG seed across `descriptors.seed` and `pipeline.seed` (`scripts/run_phase5.py:122-123`)**: `run_full_5_seeds` sets both `run_cfg["descriptors"]["seed"] = seed` and `run_cfg["pipeline"]["seed"] = seed`, giving `rng_desc` and `rng_backend` identical initial RNG seeds per run (`src/xview/pipeline.py:290-291`), though they sample unrelated distributions (walk paths vs RANSAC triplets).
5. **Unconditional computation of `T_world_first` inside query loop (`src/xview/pipeline.py:365-366`)**: `T_world_first = poses_b[first] @ P4` is evaluated on every iteration even when `oracle=False`; while it is NOT passed to the non-oracle pipeline (`L377-399`), computing a world-frame pose on every non-oracle iteration weakens structural isolation if edited carelessly.
6. **Hardcoded `20.0` key lookup in `scripts/run_phase5.py:350,385,398,411,424`**: Ablation summary extraction directly indexes `summary["success_at_d"][20.0]`, which raises `KeyError` if `evaluation.distance_thresholds_m` in config is modified to exclude `20.0`.
7. **Mismatch between `BlobConfig` dataclass defaults and `configs/default.yaml`**: `BlobConfig` (`src/xview/blobs.py:66-67`) defaults `min_blob_px=50, max_depth_m=100.0`, whereas `configs/default.yaml:54-55` sets `min_blob_px: 500, max_depth_m: null` (`run_evaluation` uses `configs/default.yaml` via `BlobConfig.from_dict`).
8. **Fig. 6e class ID difference vs main run (`configs/default.yaml:20,130-133`)**: Main run uses `classes.kept_ids = [2,3,4,5,6,7,8,15]` (`15 = Traffic-light`), whereas `ablations.class_groups` uses `9` (`Traffic-sign`) for `static` and `all`, omitting `15`.
9. **Recall definition note (`src/xview/metrics.py:122,157` vs Assumption A16)**: `metrics.py` computes `recall = TP / N` (assuming all `N` queries are ground-truth positives regardless of whether `error_m <= t_L`), whereas strict classification `TP / (TP + FN)` over localized-correct queries (`error_m <= t_L`) has denominator `count(error_m <= t_L) <= N` (`audit/05_metrics.md` evaluates strict `TP / (TP + FN)` per Step 5).
10. **Documentation gaps in `docs/assumptions.md` / `docs/deviations.md`**: `backend.mode: "stage_a"` (`configs/default.yaml:95`) omits Stage B pose-graph optimization from all main/ablation runs (not listed in `deviations.md`); `ablations.stride: 2` vs `full` `stride: 1` and Gauss-Newton `t = mean(P_db)` / `gn_damping: 1e-9` are not explicitly noted in `deviations.md`.
11. **`s` (RMS residual) vs `n_inliers` for PR ranking (`src/xview/backend.py:424`, `src/xview/metrics.py:153`, `audit/05_metrics.md:28-33`)**: Because `s` is unweighted RMS over `K_pts` Consensus inliers (`>= 3`), spurious 3-point alignments with small residual pass tight `s <= t_c` cutoffs while larger genuine inlier sets retain 2-4 m viewpoint shift residuals (`s` PR AUC = `0.1595` vs `n_inliers` PR AUC = `0.5037`, P@R=0.2 `18.45%` vs `71.14%`). Note also `G_db` vs `G_q` uses first-observation positions rather than centroid averaging (`src/xview/graph.py:252`), adding viewpoint offset variance to `s`.

---

# Step 5 — Independent Metrics Audit (`reports/full_seed_*.csv`)
Generated by `audit/audit_metrics.py` reading **only** `reports/full_seed_*.csv`.
## Exact CSV Columns Present
- Files read: `reports/full_seed_0.csv`, `reports/full_seed_1.csv`, `reports/full_seed_2.csv`, `reports/full_seed_3.csv`, `reports/full_seed_4.csv` (872 rows per seed; `j` = 29..900)
- Exact header columns (`12`): `j, error_m, s, n_inliers, n_q_vertices, n_matches, t_blob_ms, t_graph_ms, t_desc_ms, t_match_ms, t_backend_ms, t_total_ms`
- Column availability for Step 5(2): `s` present=True; `n_inliers` present=True; standalone `inlier_fraction` column present=False (`n_matches` present=True, so `inlier_fraction = n_inliers / n_matches` is derived cleanly with `0` where `n_matches == 0`).

## 1. Acc@20m Per Seed and Mean ± Std Across Seeds
- **All-query Acc@20m**: fraction of ALL `N` query windows with `error_m <= 20.0` m.
- **Accepted-only Acc@20m**: fraction of ACCEPTED queries (`np.isfinite(s)`) with `error_m <= 20.0` m.
- **Unconditional Succ@20m**: `count(isfinite(s) & (error_m <= 20.0)) / N` (reported for cross-check).

| Seed | N | Accepted (`isfinite(s)`) | Positives (`error<=20m`) | Acc@20m (All) | Acc@20m (Accepted) | Uncond Succ@20m |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 872 | 870 (99.77%) | 151 | 17.32% | 17.36% | 17.32% |
| 1 | 872 | 868 (99.54%) | 160 | 18.35% | 18.43% | 18.35% |
| 2 | 872 | 865 (99.20%) | 156 | 17.89% | 18.03% | 17.89% |
| 3 | 872 | 871 (99.89%) | 153 | 17.55% | 17.57% | 17.55% |
| 4 | 872 | 872 (100.00%) | 141 | 16.17% | 16.17% | 16.17% |
| **Mean ± Std (ddof=0)** | 872 | 869.2 | 152.2 | **17.45% ± 0.73%** | **17.51% ± 0.77%** | **17.45% ± 0.73%** |

## 2. Precision-Recall Curves (`recall = TP / (TP + FN)`, Positive = `error_m <= 20 m`)
Note: Unlike `src/xview/metrics.py` (`TP / N`), here `TP + FN = count(error_m <= 20.0)` per Step 5(2). Acceptance requires `np.isfinite(s)` plus the swept criterion (`s <= t_c`, `n_inliers >= tau`, or `inlier_fraction >= tau`).

### Per-Seed Mean ± Std and Pooled PR Summary
| Score Metric | Mode | P@R=0.2 | P@R=0.3 | P@R=0.4 | P@R=0.5 | Max Recall | PR AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| s (<= t_c) | 5-seed mean±std | 18.45% ± 1.23% | 18.45% ± 1.23% | 18.45% ± 1.23% | 18.40% ± 1.16% | 100.00% | 0.1595 ± 0.0135 |
| s (<= t_c) | Pooled (4,360 rows) | 17.92% | 17.92% | 17.92% | 17.92% | 100.00% | 0.1579 |
| n_inliers (>= tau) | 5-seed mean±std | 71.14% ± 9.33% | 54.96% ± 8.05% | 45.06% ± 6.75% | 37.21% ± 3.94% | 100.00% | 0.5037 ± 0.0398 |
| n_inliers (>= tau) | Pooled (4,360 rows) | 71.60% | 60.25% | 48.31% | 38.41% | 100.00% | 0.5028 |
| inlier_fraction (n_inliers/n_matches >= tau) | 5-seed mean±std | 25.81% ± 1.28% | 25.81% ± 1.28% | 25.36% ± 1.95% | 24.26% ± 1.31% | 100.00% | 0.2148 ± 0.0070 |
| inlier_fraction (n_inliers/n_matches >= tau) | Pooled (4,360 rows) | 24.69% | 24.69% | 24.65% | 23.84% | 100.00% | 0.2138 |

## 3. Success-vs-Distance Curve at `recall ≈ 0.3` Operating Point (`s <= t_c`)
For each seed, we select threshold `t_c` on `s` minimizing `|recall - 0.3|` (with `recall = TP / (TP + FN)`). Reported rate is `mean(error_m[accepted] <= d)` among accepted queries at that operating point (followed by unconditional `mean(accepted & (error_m <= d))` over all `N` queries for reference).

| Seed | Chosen `t_c` (m) | Achieved Recall | Accepted `n_acc` | Precision | Acc-Succ@20m | Uncond-Succ@20m |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2.5824 | 29.80% (45/151) | 312 | 14.42% | 14.42% | 5.16% |
| 1 | 2.5054 | 30.00% (48/160) | 242 | 19.83% | 19.83% | 5.50% |
| 2 | 2.6461 | 30.13% (47/156) | 312 | 15.06% | 15.06% | 5.39% |
| 3 | 2.6700 | 30.07% (46/153) | 337 | 13.65% | 13.65% | 5.28% |
| 4 | 2.5494 | 29.79% (42/141) | 273 | 15.38% | 15.38% | 4.82% |

### Success vs. Distance Across Thresholds `d` (5-Seed Mean ± Std at `recall ≈ 0.3`)
| `d` (m) | Accepted-Only Success (`<= d | accepted`) | Unconditional Success (`accepted & <= d` / `N`) |
|---:|---:|---:|
| 2 | 1.76% ± 0.65% | 0.57% ± 0.15% |
| 5 | 4.27% ± 1.49% | 1.40% ± 0.34% |
| 10 | 8.24% ± 2.25% | 2.71% ± 0.40% |
| 15 | 12.04% ± 2.38% | 3.99% ± 0.34% |
| 20 | 15.67% ± 2.16% | 5.23% ± 0.24% |
| 25 | 18.32% ± 2.30% | 6.12% ± 0.32% |
| 30 | 21.98% ± 3.31% | 7.34% ± 0.56% |
| 40 | 28.22% ± 2.05% | 9.50% ± 0.78% |
| 50 | 33.99% ± 1.34% | 11.47% ± 1.06% |

## 4. `error_m` Quantiles (10%, 25%, 50%, 75%, 90%)
| Scope | Q10 (m) | Q25 (m) | Q50 Median (m) | Q75 (m) | Q90 (m) |
|---|---:|---:|---:|---:|---:|
| Seed 0 (all 872) | 12.44 | 32.31 | 82.27 | 128.34 | 161.03 |
| Seed 1 (all 872) | 10.09 | 27.70 | 74.68 | 130.33 | 158.56 |
| Seed 2 (all 872) | 10.47 | 29.85 | 72.71 | 116.79 | 159.31 |
| Seed 3 (all 872) | 10.59 | 29.37 | 75.81 | 126.21 | 165.47 |
| Seed 4 (all 872) | 10.04 | 33.14 | 85.78 | 138.03 | 168.88 |
| **Pooled (all 4360)** | **10.55** | **30.39** | **77.54** | **128.20** | **162.79** |
| Pooled accepted (`isfinite(s)`, 4346) | 10.53 | 30.28 | 77.54 | 128.18 | 162.80 |

## 5. Temporal Slice: Even-Indexed vs Odd-Indexed Windows (Acc@20m)
Row index `0, 2, 4, ...` corresponds to odd `j` (`29, 31, ...`; 436 windows); row index `1, 3, 5, ...` corresponds to even `j` (`30, 32, ...`; 436 windows).

| Seed | Even-idx Acc@20m (All) | Odd-idx Acc@20m (All) | Diff (Even - Odd) | Even-idx Acc@20m (Accepted) | Odd-idx Acc@20m (Accepted) |
|---|---:|---:|---:|---:|---:|
| 0 | 17.89% | 16.74% | +1.15 pp | 17.97% | 16.74% |
| 1 | 16.06% | 20.64% | -4.59 pp | 16.13% | 20.74% |
| 2 | 16.97% | 18.81% | -1.83 pp | 17.21% | 18.85% |
| 3 | 18.12% | 16.97% | +1.15 pp | 18.12% | 17.01% |
| 4 | 15.37% | 16.97% | -1.61 pp | 15.37% | 16.97% |
| **Mean ± Std** | **16.88% ± 1.05%** | **18.03% ± 1.50%** | **-1.15 pp** | 16.96% ± 1.06% | 18.06% ± 1.54% |

## 6. Block-Bootstrap 95% CI for Acc@20m (Block Length = 30, 1,000 Resamples, `default_rng(2026)`)
| Scope | Point Est (All Acc@20m) | 95% CI Low | 95% CI High | CI Width (pp) |
|---|---:|---:|---:|---:|
| Seed 0 | 17.32% | 10.43% | 25.92% | 15.48 |
| Seed 1 | 18.35% | 12.27% | 25.58% | 13.31 |
| Seed 2 | 17.89% | 12.27% | 24.31% | 12.04 |
| Seed 3 | 17.55% | 11.01% | 24.77% | 13.76 |
| Seed 4 | 16.17% | 9.86% | 23.51% | 13.65 |
| **5-Seed Mean (synchronized window blocks)** | **17.45%** | **11.24%** | **24.80%** | **13.56** |
