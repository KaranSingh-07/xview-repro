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
