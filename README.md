# X-View Reproduction (`SYNTHIA-SEQS-04-SUMMER`)

Clean-room Python reproduction, controlled accuracy audit, and single-thread runtime optimization of **X-View: Graph-Based Semantic Multi-View Localization** (Gawel et al., *IEEE Robotics and Automation Letters*, 2018; `arXiv:1709.09905v3`). Evaluated on `SYNTHIA-SEQS-04-SUMMER` (`Omni_F` database vs. `Omni_B` 30-frame query windows). Using `n_inliers` consensus ranking on cached semantic graphs achieves `87.21%` precision at nominal recall `0.20` (`24.45%` discrete achieved recall, `6.44%` queries accepted), while vectorized matching, blob extraction, descriptors, and batched RANSAC cut cached single-thread Stage A latency from `503.48 ms` to `98.25 ms` (`65.44 ms` in `timing_verify.json`; power state not recorded; repeat runs `211.45–229.06 ms`) with `40/40` passing unit tests and exact discrete regression parity (continuous positions within `float32` ray-grid tolerance `rtol=1e-5, atol=1e-5`; [docs/deviations.md](docs/deviations.md) `D5`).

---

## Status Table

| Component | State (Done / Open) | Where |
|---|---|---|
| Core localization pipeline | **Done**: Stages `(a)`–`(e)` vectorized (`float32` ray-grid deviation `D5`); **Open**: ground-truth semantic segmentation only (no learned CNN frontend), Stage B unoptimized (`8136.92 ms`) | [src/xview/](src/xview/), [docs/deviations.md](docs/deviations.md) |
| Unit test suite | **Done**: `40/40` tests passing offline without `data/` | [tests/](tests/) |
| Camera & depth convention discovery | **Done**: Verified `P = -I_3`, `depth_mode: "z"` (`SYNTHIA-SEQS-04-SUMMER`) | [configs/conventions.yaml](configs/conventions.yaml), [scripts/setup/discover_conventions.py](scripts/setup/discover_conventions.py) |
| Parameter ablations (`6a`, `6b`, `6c`, `6e`) | **Done**: 5 seeds (`0..4`) with block-bootstrap 95% CIs; **Open**: single sequence (`901` frames), `25.65%` (`108/421`) Held-Out poses revisit within `20 m` of Dev | [results/tables/b4_ablation_5seed_summary.csv](results/tables/b4_ablation_5seed_summary.csv), [scripts/audit/audit_b4_ablations_5seed.py](scripts/audit/audit_b4_ablations_5seed.py) |
| Accuracy audit (`Q1`–`Q3`) | **Done**: Reconciled `22.71%` unfiltered vs `87.21%` P@R=0.20; **Open**: numerous paper hyperparameters/PR equations `UNKNOWN` (`arXiv:1709.09905v3`, placeholder official repo) | [results/accuracy_findings.md](results/accuracy_findings.md), [docs/paper_spec.md](docs/paper_spec.md) |
| Runtime optimization & regression gate | **Done**: Cached Stage A `5.12x` faster than pinned baseline, exact discrete gate + `rtol=1e-5, atol=1e-5` continuous parity; **Open**: Stage B (`8136.92 ms`), `power state not recorded` in `timing_after`/`verify`, `float32` vs `float64` timing inconclusive (`D5`) | [scripts/performance/regression_gate.py](scripts/performance/regression_gate.py), [results/timing/timing_comparison.md](results/timing/timing_comparison.md) |
| Final audit report | **Done**: Synchronized Markdown, 3-page PDF, and canonical `numbers.json` registry | [report/XView_Audit_Report.md](report/XView_Audit_Report.md), [report/XView_Audit_Report.pdf](report/XView_Audit_Report.pdf), [results/numbers.json](results/numbers.json) |

Open / `UNKNOWN` paper items (documented in [docs/paper_spec.md](docs/paper_spec.md)): official repository `ethz-asl/x-view` contains only a placeholder `README.md`, and `arXiv:1709.09905v3` omits the exact formula/units for consensus score `s`, `t_c` grid, `edge_radius_m`, `min_blob_px`, `max_depth_m`, `top_k`, `ransac_iters`, `inlier_thresh_m`, optimizer weights, PR recall denominator definition, and numeric Fig. 6/7 curve coordinates.

---

## Results at a Glance

All values below are copied verbatim from [results/numbers.json](results/numbers.json) (872 windows/seed, seeds `0..4`, localization threshold `20 m`).

### Localization Accuracy & Ranking ([results/numbers.json](results/numbers.json))
- **Unfiltered `Acc@20m` (canonical `[2..9]` kept classes, `V_db = 1210`)**: **`22.71%`** +/- **`1.61%`** (`median error = 59.52 m`; source: `results/reference/canonical_numbers.json`). Unspecified paper parameters (`edge_radius_m`, `min_blob_px`, `inlier_thresh_m`, `ransac_iters`, `top_k`) are treated per [docs/assumptions.md](docs/assumptions.md).
- **Filtered operating point (`n_inliers >= tau`, `Recall = TP/(TP+FN)`)**:
  - Nominal `R = 0.10`: precision **`95.49%`** (`results/tables/b2_operating_points.csv`).
  - Nominal `R = 0.20`: precision **`87.21%`** +/- **`4.58%`** at discrete achieved recall **`24.45%`** with **`6.44%`** of all queries accepted (`results/reference/canonical_numbers.json`, `results/tables/b2_operating_points.csv`).
  - `n_inliers` PR AUC: **`0.6347`** (`(0,1)`-anchored, `results/tables/q2a_paper_comparison.csv`) / **`0.6288`** (discrete `pr_curve_inliers`, `results/reference/canonical_numbers.json`); global `AUROC =` **`0.799`** (`results/tables/q3b_score_auroc_prauc.csv`).
- **Unweighted RMS residual (`s <= t_c`)**: precision **`16.71%`** at nominal `R = 0.20` (`results/tables/b2_operating_points.csv`); PR AUC **`0.1952`** over correct queries / **`0.0446`** over all queries (`results/tables/q2a_paper_comparison.csv`); global `AUROC =` **`0.451`** due to overfitting on `3–5`-inlier false alignments (**`50.69%`** of wrong queries fall in `n_inliers = 3..5`, `results/tables/q3c_wrong_by_inliers.csv`).
- **Paper reference (`arXiv:1709.09905v3`)**: **`85%`** accuracy within **`20 m`** at a chosen high-precision PR operating point (`docs/paper_spec.md`).

### Single-Thread Runtime (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`)
Measured on `Intel(R) Core(TM) Ultra 7 155H` with `--pin-cpu 0 --skip-recomputed` along the **cached Stage A path** (`1f blob + (b2) cached G_q + walks + match + Stage A`, 3 warm-up + 30 benchmark windows in `results/reference/bench_windows.json`). While `timing_baseline_v2.json` recorded battery (`BatteryStatus=1, 44%`), **`power state is not recorded`** in `timing_baseline.json`, `timing_after.json`, `timing_verify.json`, or `results/tables/timing_after_full_b1.json`. Two repeat cached-Stage-A runs measured **`211.45–229.06 ms`** (mean `220.25 ms`), and `float32` vs. `float64` ray grids was inconclusive (`+7.04 ms` total mean / `+9.45 ms` blob mean within `~16–18 ms` noise; `float32` kept as `D5`, not a speedup). **Paper Table I caveats (`371.3 +/- 108.5 ms`)**: paper hardware differs (single core `Xeon E3-1226 @ 3.30 GHz`), paper implementation language is **not stated**, and Table I per-frame vs. iterative `G_q` merging scope between `(a)` and `(b)` is `UNKNOWN` ([docs/paper_spec.md](docs/paper_spec.md)), so `(a)` and `(b)` should be compared **combined** (not 1-to-1).

| Stage | Unpinned Baseline (power n/r) | Pinned Baseline (`v2`, battery) | Optimized (`timing_after.json`, power n/r) | Verify Run (`timing_verify.json`, power n/r) | Internal Speedup (`after vs v2`) | Paper Table I (Xeon E3-1226, lang. not stated) | Source (`results/numbers.json`) |
|---|---:|---:|---:|---:|---:|---:|---|
| (a) Blob extraction (1 frame) | `269.56 ms` | `179.66 ms` | `50.38 ms` | `29.66 ms` | `3.57x` | `2.73 +/- 0.65 ms` *(compare `(a)+(b)` combined)* | `results/timing/timing_after.json` |
| (b2) `G_q` 30-frame `[cached]` | `40.55 ms` | `27.59 ms` | `17.76 ms` | `14.65 ms` | — | `337.39 +/- 92.81 ms` *(incl. frame merging)* | `results/timing/timing_after.json` |
| (c) Random walks (`G_q`) | `99.46 ms` | `56.18 ms` | `11.61 ms` | `8.58 ms` | `4.84x` | `1.38 +/- 0.82 ms` | `results/timing/timing_after.json` |
| (d) Matching (`DbIndex`) | `250.98 ms` | `108.51 ms` | `6.58 ms` | `4.71 ms` | `16.49x` | `7.30 +/- 4.51 ms` | `results/timing/timing_after.json` |
| (e) Stage A (`RANSAC+GN`) | `320.01 ms` | `131.52 ms` | `11.92 ms` | `7.84 ms` | `11.03x` | `22.50 +/- 9.71 ms` | `results/timing/timing_after.json` |
| **Total Cached Stage A** | **`980.56 ms`** | **`503.48 ms`** | **`98.25 ms`** | **`65.44 ms`** | **`5.12x`** (`9.98x` vs unpinned) | **`371.3 +/- 108.5 ms`** *(scope/HW/lang differ)* | `results/timing/timing_after.json` |

Clock/thermal variance shifted cached Stage A by **`1.50x`** between `timing_after.json` (`98.25 ms`) and `timing_verify.json` (`65.44 ms`, vs. `63.01 ms` in `results/tables/timing_after_full_b1.json` and `211.45–229.06 ms` in repeat runs; `power state not recorded`). Stage B pose-graph optimization takes **`8136.92 ms`** (`results/tables/d3_stage_b_timing.json`), and uncached 30-frame `(b1)` `G_q` recomputation takes **`843.97 ms`** (`results/tables/timing_after_full_b1.json`).

---

## Repository Structure

```text
xview-repro/
├── .gitignore                                       # Ignores dataset, generated reports/, cache/, *.pkl, *.prof, logs
├── pytest.ini                                       # Pytest discovery configuration (tests/test_*.py)
├── README.md                                        # Top-level guide, benchmark results, setup, and run commands
├── requirements.txt                                 # Pinned Python dependency versions (numpy, scipy, opencv-python, PyYAML, matplotlib, pytest)
├── configs/                                         # YAML configuration files
│   ├── conventions.yaml                             # Verified SYNTHIA camera convention (P = -I_3, depth_mode: z)
│   └── default.yaml                                 # Pipeline hyperparameters, class IDs, thresholds, and ablation settings
├── docs/                                            # Project documentation and specification notes
│   ├── README.md                                    # Documentation index mapping each document to what it covers
│   ├── assumptions.md                               # Design assumptions (A1-A17) for paper parameters left unspecified
│   ├── deviations.md                                # Deliberate departures (D1-D5) from reference notes
│   └── paper_spec.md                                # Verified Gawel et al. (arXiv:1709.09905v3) specs and UNKNOWN items
├── report/                                          # Final audit report
│   ├── XView_Audit_Report.md                        # Markdown audit report (accuracy audit Q1-Q3, runtime comparison, caveats)
│   └── XView_Audit_Report.pdf                       # 3-page formatted PDF export of XView_Audit_Report.md
├── results/                                         # Canonical quantitative results, figures, tables, and gate references
│   ├── accuracy_findings.md                         # Detailed Q1-Q3 accuracy reconciliation with confidence intervals
│   ├── numbers.json                                 # Canonical JSON registry of every quoted number and source path
│   ├── profile_summary.md                           # Top-5 cProfile runtime hotspots per pipeline stage
│   ├── figures/                                     # Curated report and diagnostic plots
│   │   ├── convention_topdown_winner.png            # Top-down static point cloud alignment under -x-y-z_z convention
│   │   ├── graph_db_stretch.png                     # Top-down view of semantic database graph G_db
│   │   ├── graph_query_window.png                   # Top-down view of a 30-frame local query graph G_q
│   │   ├── q1b_graph_size_vs_acc.png                # Unfiltered Acc@20m across query graph vertex count bins
│   │   ├── q1d_aliasing_hist.png                    # Histogram of GT-consistent top-5 matches per query
│   │   ├── q2a_pr_curves.png                        # Precision-Recall curves for n_inliers vs s <= t_c
│   │   ├── q2b_ablations.png                        # 5-seed PR curves for ablations 6a, 6b, 6c, and 6e
│   │   ├── q3b_score_distributions.png              # Correct vs wrong score histograms across confidence variants
│   │   ├── q3c_rms_vs_inliers.png                   # RMS residual s vs n_inliers scatter and wrong-query breakdown
│   │   └── q3d_heldout_pr.png                       # Held-out segment PR comparison across confidence variants
│   ├── per_query/                                   # Per-query CSV outputs retained for offline re-analysis without dataset
│   │   ├── ablation_6a_per_query.csv                # Per-query results for descriptor (n, m) ablation
│   │   ├── ablation_6b_per_query.csv                # Per-query results for query window length ablation (L=15 vs 30)
│   │   ├── ablation_6c_per_query.csv                # Per-query results for merge distance ablation (5, 10, 20 m)
│   │   ├── ablation_6e_per_query.csv                # Per-query results for semantic class-group ablation
│   │   ├── per_query_seed_0.csv                     # Full 872-window per-query audit CSV (seed 0)
│   │   ├── per_query_seed_1.csv                     # Full 872-window per-query audit CSV (seed 1)
│   │   ├── per_query_seed_2.csv                     # Full 872-window per-query audit CSV (seed 2)
│   │   ├── per_query_seed_3.csv                     # Full 872-window per-query audit CSV (seed 3)
│   │   └── per_query_seed_4.csv                     # Full 872-window per-query audit CSV (seed 4)
│   ├── reference/                                   # Reference snapshots used by regression gate and benchmark harness
│   │   ├── bench_windows.json                       # Fixed 3 warm-up + 30 benchmark window frame indices
│   │   ├── canonical_numbers.json                   # Aggregate canonical 5-seed metrics and parity statistics
│   │   ├── canonical_seed_0.csv                     # Canonical 872-window evaluation CSV (seed 0)
│   │   ├── canonical_seed_1.csv                     # Canonical 872-window evaluation CSV (seed 1)
│   │   ├── canonical_seed_2.csv                     # Canonical 872-window evaluation CSV (seed 2)
│   │   ├── canonical_seed_3.csv                     # Canonical 872-window evaluation CSV (seed 3)
│   │   ├── canonical_seed_4.csv                     # Canonical 872-window evaluation CSV (seed 4)
│   │   ├── gate_baseline_ref.json                   # Metadata for 30-window regression gate baseline snapshot
│   │   └── gate_baseline_ref.npz                    # Reference arrays for 30-window stage parity checks
│   ├── tables/                                      # Summary tables backing report metrics and figures
│   │   ├── b1_graph_size_bins.csv                   # Accuracy across query vertex bins (All, Dev, Held-Out)
│   │   ├── b2_operating_points.csv                  # Discrete operating points and acceptance identity check
│   │   ├── b4_ablation_5seed_summary.csv            # 5-seed ablation summary with circular block-bootstrap 95% CIs
│   │   ├── b5_selection_leakage.json                # Dev vs Held-Out frame disjointness and 3D revisit overlap stats
│   │   ├── b6_within_bin_auroc_s.csv                # Within-bin AUROC of -s stratified by n_inliers
│   │   ├── c1_inlier_thresh_summary.csv             # 5-seed sensitivity summary for backend.inlier_thresh_m
│   │   ├── c2_min_blob_px_summary.csv               # 5-seed sensitivity summary for blobs.min_blob_px
│   │   ├── d3_stage_b_timing.json                   # Unsoaked single-thread Stage B pose-graph timing log
│   │   ├── graph_stats_summary.json                 # JSON summary of G_db and G_q vertex/edge/degree distributions
│   │   ├── graph_stats_summary.md                   # Markdown summary of G_db and G_q graph topology statistics
│   │   ├── paper_figure_template.csv                # Blank digitization template for Paper Fig. 6/7 curve extraction
│   │   ├── q1a_operating_points.csv                 # Full operating-point sweep (R=0.05..0.50)
│   │   ├── q1b_graph_size_bins.csv                  # Initial fine-binned query graph size breakdown
│   │   ├── q1c_vertex_position_error.csv            # Nearest same-class centroid and top-5 match offset quantiles
│   │   ├── q1d_aliasing.csv                         # Top-5 descriptor match aliasing and <3 inlier rates
│   │   ├── q1e_gt_alignment.csv                     # Omni_B to Omni_F ground-truth static alignment verification
│   │   ├── q2a_paper_comparison.csv                 # Side-by-side PR AUC and P@R=0.20 comparison vs paper_spec
│   │   ├── q2a_pr_curves.csv                        # Anchored 201-point PR curve coordinates
│   │   ├── q2b_ablation_summary.csv                 # Single-seed ablation summary table
│   │   ├── q3b_score_auroc_prauc.csv                # Pooled AUROC, PR AUC, and P@R=0.20 across 5 confidence scores
│   │   ├── q3c_wrong_by_inliers.csv                 # Distribution of wrong localizations and median s by n_inliers bin
│   │   ├── q3d_heldout_variants.csv                 # Dev-tuned vs Held-Out confidence variant comparison
│   │   ├── sensitivity_summary.md                   # Synthesis of inlier_thresh_m and min_blob_px sensitivity results
│   │   └── timing_after_full_b1.json                # Unsoaked timing run including 30-frame recomputed blobs (b1)
│   └── timing/                                      # Single-thread timing benchmarks before and after optimization
│       ├── timing_after.json                        # Vectorized Stage A benchmark (pinned CPU 0, power state not recorded)
│       ├── timing_after.md                          # Markdown table for timing_after.json
│       ├── timing_baseline.json                     # Initial unpinned single-thread timing baseline (power state not recorded)
│       ├── timing_baseline.md                       # Markdown table for timing_baseline.json
│       ├── timing_baseline_v2.json                  # Pinned cached baseline (mean of two repeatable runs, battery)
│       ├── timing_baseline_v2.md                    # Markdown breakdown of pinned baseline and sub-timers
│       ├── timing_comparison.md                     # Before/after/paper runtime summary and remaining gap analysis
│       └── timing_verify.json                       # Verification timing JSON (power state not recorded)
├── scripts/                                         # Executable CLI scripts grouped by role
│   ├── audit/                                       # Controlled accuracy, sensitivity, and repeatability audit scripts
│   │   ├── audit_a2_determinism.py                  # Verify bit-exact run_evaluation determinism on seed 0
│   │   ├── audit_a3_compare.py                      # Cross-script and 2x2 factorial seed-0 diagnostics
│   │   ├── audit_a5_canonical.py                    # Generate canonical 5-seed evaluation CSVs and aggregates
│   │   ├── audit_b1_graph_size.py                   # Analyze accuracy vs query graph vertex count (Dev vs Held-Out)
│   │   ├── audit_b2_operating_points.py             # Reconcile discrete achieved recall and acceptance fraction identity
│   │   ├── audit_b3_paper_check.py                  # Anchor PR comparison table to paper_spec and emit template CSV
│   │   ├── audit_b4_ablations_5seed.py              # Run ablations 6a, 6b, 6c, 6e across all 5 seeds with CIs
│   │   ├── audit_b5_leakage.py                      # Compute Dev vs Held-Out frame and 3D spatial overlap
│   │   ├── audit_b6_within_bin_auroc.py             # Measure within-bin -s AUROC inside fixed n_inliers strata
│   │   ├── audit_c1_inlier_thresh.py                # Evaluate sensitivity to backend.inlier_thresh_m in {5,10,15,20}
│   │   ├── audit_c2_min_blob_px.py                  # Evaluate sensitivity to blobs.min_blob_px in {500,1000,2000}
│   │   ├── audit_d2_analyze.py                      # Compare back-to-back timing runs for throttling drift
│   │   ├── audit_d5_finalize.py                     # Aggregate repeatable timing_baseline_v2 summary
│   │   ├── audit_graph_stats.py                     # Collect G_db and 872-window G_q topology distributions
│   │   ├── audit_phase2a_analyze.py                 # Analyze Q1-Q3 tables and regenerate curated audit figures
│   │   ├── audit_phase2a_collect.py                 # Collect 5-seed per-query and ablation CSVs from SYNTHIA
│   │   ├── audit_q1e_gt_check.py                    # Verify Omni_B to Omni_F ground-truth static alignment
│   │   └── README.md                                # Inventory of audit script inputs, outputs, dataset need, and run order
│   ├── performance/                                 # Single-thread profiling, benchmarking, and regression gate
│   │   ├── bench_timing.py                          # Single-threaded per-stage benchmark harness (--pin-cpu, --skip-recomputed)
│   │   ├── profile_stages.py                        # cProfile per-stage hotspot profiler across bench windows
│   │   └── regression_gate.py                       # Verifies 40/40 pytest, brute-force parity, 30-win & 5-seed parity
│   ├── run/                                         # End-to-end evaluation, visualization, and figure scripts
│   │   ├── diagnose_matching.py                     # Sweep (n, m) random-walk parameters across 100 query windows
│   │   ├── make_figs.py                             # Generate PR, success, and ablation figures from evaluation CSVs
│   │   ├── run_eval.py                              # Run single-seed Stage A or Stage B localization evaluation
│   │   ├── run_phase5.py                            # Run full 5-seed eval, ablations, Stage B compare, and sanity check
│   │   └── viz_graph.py                             # Render top-down semantic graph plots and vertex histograms
│   └── setup/                                       # Dataset sanity and convention discovery utilities
│       ├── check_data.py                            # Verify SYNTHIA frame counts, depth shapes, poses, and class IDs
│       └── discover_conventions.py                  # Search 24 signed axis permutations x {z, range} depth modes
├── src/                                             # Core X-View Python package
│   └── xview/
│       ├── __init__.py                              # Package marker and public exports
│       ├── backend.py                               # Stage A (ransac_rigid, refine_gauss_newton) & Stage B (pose_graph_optimize)
│       ├── blobs.py                                 # Semantic blob extraction (extract_blobs, morphology, CC, 3D medians)
│       ├── dataset.py                               # SynthiaSeq adapter, SYNTHIA_CLASS_IDS, and map_classes
│       ├── descriptors.py                           # Non-backtracking random-walk generation and row encoding
│       ├── geometry.py                              # Cached ray grid, backproject, transform_points, invert
│       ├── graph.py                                 # SemanticGraph, build_db_graph, and build_query_graph
│       ├── matching.py                              # DbIndex sparse CSR matching (match) and brute_force_match
│       ├── metrics.py                               # loc_error, pr_curve, pr_curve_inliers, success_curve, CSV export
│       └── pipeline.py                              # run_evaluation, build_sequence_cache, filter_blob_cache
└── tests/                                           # Unit and integration test suite
    ├── test_core.py                                 # Tests for xview.geometry and xview.dataset
    ├── test_phase2.py                               # Tests for xview.blobs and xview.graph
    ├── test_phase3.py                               # Tests for xview.descriptors and xview.matching
    ├── test_phase4.py                               # Tests for Stage A/B backends, metrics, and synthetic oracle pipeline
    └── test_phase5.py                               # Tests for SequenceCache equivalence, class filtering, and figure helpers
```

---

## Pipeline Overview

```text
SYNTHIA RGB-D + Labels + Poses (Omni_F DB, Omni_B Query)
   │
   ▼  Sec. III-B  [blobs.py: extract_blobs]
   │  Per-class mask -> 4px dilate/erode -> 8-CC -> min_blob_px -> 3D median centroid
   ▼  Sec. III-B  [graph.py: SemanticGraph, build_db_graph, build_query_graph]
   │  Merge vertices within 10 m -> connect edges within 20 m -> G_db (world), G_q (local)
   ▼  Sec. III-C  [descriptors.py: random_walk_descriptors, encode_rows]
   │  Sample n=200 unique non-backtracking length m=4 semantic class-ID walks/vertex
   ▼  Sec. III-D  [matching.py: DbIndex, match, brute_force_match]
   │  Sparse CSR multiset histogram intersection -> top-k=5 same-class matches/vertex
   ▼  Sec. III-E  [backend.py: localize_query_stage_a / Stage B: localize_query_stage_b]
   │  Stage A: 3-pt Umeyama RANSAC (1000 iters) + SE(3) Gauss-Newton (refine_gauss_newton)
   ▼  Sec. IV-C   [metrics.py: loc_error, pr_curve, pr_curve_inliers, precision_at_recall]
      Aggregate via [pipeline.py: run_evaluation] -> per-query CSVs & PR/Success curves
```

---

## Setup

- **Python**: Tested on Python `3.13.14` (`requirements.txt`).
- **Install dependencies**:
  - PowerShell:
    ```powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    ```
  - Linux / macOS:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```
- **Dataset (not included in repository)**:
  Download `SYNTHIA-SEQS-04-SUMMER` from the official SYNTHIA portal (<https://synthia-dataset.net/>) and extract it to:
  ```text
  data/synthia/SYNTHIA-SEQS-04-SUMMER/
  ```
  Subject to the SYNTHIA Creative Commons Attribution-NonCommercial-ShareAlike 3.0 (`CC BY-NC-SA 3.0`) non-commercial license.

---

## How to Run

### What Runs Without the Dataset (`data/`)
On a clean clone without `data/synthia/`, the following work offline using synthetic tests and the retained files in `results/reference/`, `results/per_query/`, and `results/tables/`:
- **All 40 unit tests**: `python -m pytest tests/ -q` (`40 passed` in ~`1.5–4.5 s`).
- **Offline audit analyses**:
  - `python scripts/audit/audit_b1_graph_size.py`
  - `python scripts/audit/audit_b2_operating_points.py`
  - `python scripts/audit/audit_b3_paper_check.py`
  - `python scripts/audit/audit_b6_within_bin_auroc.py`
  - `python scripts/audit/audit_phase2a_analyze.py` *(runs Q1a/b/d, Q2, Q3 from `results/per_query/`; skips Q1c `.npz` offsets unless generated with `data/`)*
- Scripts requiring `data/synthia/` (`scripts/setup/*`, `scripts/run/*`, `scripts/performance/*`, collector audit scripts) print usage via `--help` offline and fail cleanly with missing-dataset errors if executed end-to-end without `data/`.

### Commands (PowerShell & Linux/macOS)

1. **Unit tests (40 tests, expected: `40 passed`, ~2 s)**:
   - PowerShell / Linux / macOS:
     ```bash
     python -m pytest -p no:langsmith tests/ -q
     ```
2. **Regression gate (requires `data/`, expected: `40 passed`, `[GATE 30-win PASS]`)**:
   - Quick parity check (40 tests + brute-force match + 30 benchmark windows):
     ```bash
     python scripts/performance/regression_gate.py
     ```
   - Full 5-seed parity check (`--workers 2` default avoids Windows OpenCV DLL paging-file limits; ~10 min first run if building blob cache):
     ```bash
     python scripts/performance/regression_gate.py --full-5seed
     ```
     *(Pass `--cold-cache` to ignore any pre-existing `.seq_cache.pkl` and rebuild from raw images.)*
3. **Dataset checks & convention discovery (requires `data/`)**:
   ```bash
   python scripts/setup/check_data.py
   python scripts/setup/discover_conventions.py
   ```
4. **Single-seed evaluation (requires `data/`, ~10–12 min for all 872 queries or `--max_queries 5` smoke run in ~10 s)**:
   ```bash
   python scripts/run/run_eval.py --backend stage_a --max_queries 5 --out reports/smoke_stage_a.csv
   python scripts/run/run_eval.py --backend stage_a --out reports/eval_stage_a.csv
   ```
5. **5-seed evaluation, ablations & figures (requires `data/`)**:
   ```bash
   python -u scripts/run/run_phase5.py --stage all
   python -u scripts/run/run_phase5.py --stage stage_b_compare
   python scripts/run/make_figs.py --reports reports
   ```
6. **Single-thread timing benchmark (requires `data/`, expected cached total `~65–98 ms` on Intel Core Ultra 7 155H)**:
   - PowerShell:
     ```powershell
     $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:PYTHONHASHSEED="0"
     python scripts/performance/bench_timing.py --pin-cpu 0 --skip-recomputed --out-prefix timing_verify
     ```
   - Linux / macOS:
     ```bash
     OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 \
       python scripts/performance/bench_timing.py --skip-recomputed --out-prefix timing_verify
     ```
7. **Audit & diagnostic scripts**:
   See [scripts/audit/README.md](scripts/audit/README.md) for the offline vs. dataset-dependent audit execution order and input matrix, plus `python scripts/run/viz_graph.py` and `python scripts/run/diagnose_matching.py`.

---

## Reproducibility

- **Environment**: Tested on **Python `3.13.14`** with pinned dependencies in [requirements.txt](requirements.txt) (`numpy==2.4.3`, `scipy==1.17.1`, `opencv-python==4.13.0.92`, `PyYAML==6.0.3`, `matplotlib==3.10.8`, `pytest==9.0.2`).
- **Deterministic evaluation**: All stochastic stages pass explicit `np.random.default_rng(seed)` instances (`D1` in [docs/deviations.md](docs/deviations.md)), `PYTHONHASHSEED=0`, and single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`), yielding reproducible evaluation across seeds `0..4`.
- **Regression gate ([scripts/performance/regression_gate.py](scripts/performance/regression_gate.py))**:
  - Default check runs all `40` unit tests, `DbIndex` vs. `brute_force_match` parity, and `30` benchmark windows against `results/reference/gate_baseline_ref.npz`.
  - Pass `--cold-cache` to ignore any pre-existing `.seq_cache.pkl` and rebuild `cache/.seq_cache.pkl` from raw dataset images.
  - Pass `--full-5seed` to also verify all `5 x 872 = 4,360` windows against `results/reference/canonical_seed_0..4.csv` and `results/reference/canonical_numbers.json`. Default `--workers 2` avoids Windows OpenCV DLL paging-file limits that occur with `5` concurrent worker processes.

---

## Where Results and Documents Are

- **`report/`**: Final audit report in Markdown ([XView_Audit_Report.md](report/XView_Audit_Report.md)) and PDF ([XView_Audit_Report.pdf](report/XView_Audit_Report.pdf)).
- **`results/`**: Canonical numbers registry ([numbers.json](results/numbers.json)), reconciled accuracy audit ([accuracy_findings.md](results/accuracy_findings.md)), cProfile summary ([profile_summary.md](results/profile_summary.md)), curated plots (`figures/`), summary tables (`tables/`), timing benchmarks (`timing/`), retained per-query CSVs (`per_query/`), and gate references (`reference/`).
- **`docs/`**: Document index ([docs/README.md](docs/README.md)), design assumptions ([assumptions.md](docs/assumptions.md)), deviations ([deviations.md](docs/deviations.md)), and verified paper specifications ([paper_spec.md](docs/paper_spec.md)).

---

## Conventions and Assumptions

- **Camera axis & depth convention** ([configs/conventions.yaml](configs/conventions.yaml)): `P = -I_3`, `depth_mode: "z"`, restoring right-handed camera frames (`det(R @ P) = +1`).
- **Assumptions** ([docs/assumptions.md](docs/assumptions.md)): Tracks `A1`–`A17` (depth scaling, `500 px` min blob size, `10 m` vertex merge distance, `20 m` edge radius, `n=200, m=4` descriptor defaults, `5 m` RANSAC threshold, and class group splits).
- **Deviations** ([docs/deviations.md](docs/deviations.md)): Explicit seeded `np.random.default_rng` (`D1`), pose sign-permutation fix (`D2`), manual z-depth tie-break over range (`D3`), Umeyama translation initialization `T_init[:3, 3]` in `refine_gauss_newton` (`D4`), and `float32` ray-grid caching (`D5`).

---

## Known Limitations

- **Single dataset sequence**: Only `SYNTHIA-SEQS-04-SUMMER` (`901` frames) is evaluated; `25.65%` (`108/421`) of Held-Out poses (`j=480..900`) lie within `20 m` of Dev poses (`j=29..449`) due to trajectory revisits (`results/tables/b5_selection_leakage.json`).
- **Ground-truth semantic labels**: Uses ground-truth SYNTHIA segmentation rather than a learned CNN frontend.
- **Unspecified paper hyperparameters**: Core thresholds, score equation `s`, recall denominator, and numeric Fig. 6/7 curve coordinates are undocumented in `arXiv:1709.09905v3` (`docs/paper_spec.md`).
- **Hardware & power-state sensitivity**: Power state is not recorded in `timing_after.json` (`98.25 ms`), `timing_verify.json` (`65.44 ms`, `1.50x` variance), or `results/tables/timing_after_full_b1.json` (`63.01 ms`), repeat cached-Stage-A runs spanned `211.45–229.06 ms`, and benchmarks ran on `Intel(R) Core(TM) Ultra 7 155H` rather than the paper's `Xeon E3-1226` @ `3.30 GHz` (implementation language not stated).
- **Stage B back-end**: Pose-graph optimization remains unvectorized (`8136.92 ms`/query, `results/tables/d3_stage_b_timing.json`).

---

## Citations & Licenses

- **Paper Citation**:
  > Abel Gawel, Carlo Del Don, Roland Siegwart, Juan Nieto, and Cesar Cadena, *"X-View: Graph-Based Semantic Multi-View Localization"*, *IEEE Robotics and Automation Letters (RA-L)*, 2018 (`arXiv:1709.09905v3`).
- **Dataset Citation & License**:
  > German Ros, Laura Sellart, Joanna Materzynska, David Vazquez, and Antonio M. Lopez, *"The SYNTHIA Dataset: A Large Collection of Synthetic Images for Semantic Segmentation of Urban Scenes"*, *IEEE CVPR*, 2016, pp. 3234–3243. Provided by CVC (Barcelona) under `CC BY-NC-SA 3.0` for non-commercial use.
- **Repository License**: No license specified.
