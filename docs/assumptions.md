# Assumptions

Choices the X-View paper (Gawel et al., RA-L 2018) leaves open or
under-specifies. Each assumption is tracked by ID and referenced in both
`configs/default.yaml` and the code.

| ID  | Topic | Paper says | Our choice | Rationale |
|-----|-------|-----------|------------|-----------|
| A1  | Depth interpretation | "depth images" – does not state whether stored value is z-depth or Euclidean range | Discovered empirically by `scripts/setup/discover_conventions.py`; written to `configs/conventions.yaml` | Must match camera model for correct back-projection |
| A2  | Camera axis convention | Not documented for SYNTHIA | Discovered empirically by `scripts/setup/discover_conventions.py`; a signed permutation matrix P applied as `cam_to_world = pose @ blockdiag(P, 1)` | Rotation blocks have det ≈ −1; a convention fix P restores det = +1 |
| A3  | Class merging | Table I lists 8 classes; Pedestrian (10), Bicycle (11), Lane-marking (12), and Traffic-light (15) dropped. Traffic-sign (9) kept. | Map kept IDs → 0..7; everything else → 255 (void) | Follows Table I / project spec (`classes.kept_ids`) consistently across main run and ablations |
| A4  | Depth unit | "depth in centimetres" (SYNTHIA README) | Multiply raw uint16 by 0.01 to get metres | Standard for SYNTHIA |
| A5  | Maximum depth | Not stated | `depth.max_m: 100.0` at dataset read; `blobs.max_depth_m: null` | Sky/void pixels often have 0 or 65535; no extra cap in `extract_blobs` beyond valid finite depth |
| A6  | Minimum blob size | Not stated | 500 pixels (`min_blob_px`) | Filters out small noisy regions and distant fragments |
| A7  | Blob morphology & connectivity | Semantic blobs per class | 4 px elliptical dilate-then-erode + 8-connected components | Smooths small holes while preserving thin structures (poles, fences) |
| A8  | Same-class vertex merge distance | Spatial proximity merge across frames | 10.0 m (`merge_dist_m`) | Merges repeated observations of the same object across frames to keep ~20–40 vertices per 30-frame window |
| A9  | Query window stride | Evaluates 30-frame query submaps (`j-29 .. j`) | Stride 1 (`query_window_stride: 1`) for full evaluation (872 windows/seed) | Evaluates every 30-frame window ending at `j = 29..900` |
| A10 | Edge connection radius | "spatially adjacent nodes" – threshold not given | 20.0 m (`edge_radius_m`) | Connects neighbouring semantic objects across urban street scenes |
| A11 | Random-walk descriptor defaults | Sec. III-C uses random walks of length `m` and count `n` | `n_walks: 200`, `walk_length: 4`, `no_backtrack: true`, `exclude_dup: true`, `max_attempts_mult: 5`, `encode_base: 128` | Swept across `(200,3)..(500,5)` in `scripts/run/diagnose_matching.py`; base 128 bijectively encodes non-negative `int8` class IDs up to `m <= 8` |
| A12 | Descriptor similarity metric | Sec. III-D compares identical walk rows | Multiset row intersection `sum_c min(cnt_q(c), cnt_db(c)) / n_valid_q` (same seed class only, ignoring `-1` padding) | Guaranteed in `[0, 1]`; uses `(db_vertex, count)` in `DbIndex`; exact 1-to-1 match of identical walk rows gives `1.0` |
| A13 | Top-K matches | Not stated | 5 (`top_k: 5`) | Standard retrieval setting per query vertex |
| A14 | RANSAC iterations | Sec. III-E uses 3-point RANSAC | 1,000 iterations (`ransac_iters: 1000`) | High probability of sampling an all-inlier triplet while keeping back-end latency low |
| A15 | RANSAC inlier threshold | Not stated | 5.0 m (`inlier_thresh_m: 5.0`) | Accounts for viewpoint-induced median centroid shift between `Omni_F` and `Omni_B` (~2–5 m) |
| A16 | Recall definition in PR curve | Sec. IV-C reports PR curves over residual threshold $t_c$ | $\text{Precision} = \text{TP} / |\text{accepted}|$ (1.0 if none accepted); $\text{Recall} = \text{TP} / N_{\text{queries}}$ | Every query window has a true DB pose, so $\text{TP} + \text{FN} = N_{\text{queries}}$ |
| A17 | Class groups in Fig. 6e ablation | Static vs. dynamic vs. all semantic classes | `static = [2,3,4,5,6,7,9]`, `dynamic = [8]` (Car only), `all = [2,3,4,5,6,7,8,9]` | Matches `classes.kept_ids` (`[2..9]`) exactly; Pedestrian 10, Bicycle 11, and Traffic-light 15 remain excluded |
