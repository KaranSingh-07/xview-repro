# X-View (RA-L 2018) Reproduction: Verification, Accuracy & Runtime Audit

**Reference Baseline:** `[2..9]` kept classes (`V_db = 1210`) | **Dataset:** `SYNTHIA-SEQS-04-SUMMER` (`Omni_F` DB, `Omni_B` 30-frame query windows)

---

## 1. Purpose and Summary

This audit verifies our Python reproduction of X-View (Gawel et al., RA-L 2018) on `SYNTHIA-SEQS-04-SUMMER` (`5` seeds x `872` windows) after discrepancies were found in an earlier summary. We traced the stale baseline (`17.45%` -> **`22.71%`** unfiltered `Acc@20m`) to an outdated class configuration, decomposed why accuracy sits at `22.71%` (`98.39%` false matches at `<= 5 m`, `6.70 m` centroid shift), and proved why `n_inliers` (`AUROC = 0.799`, `87.21%` P@R=0.20) beats RMS residual `-s` (`AUROC = 0.451`). Finally, vectorization reduced cached single-thread runtime from `503.48 ms` (`980.56 ms` initial unpinned) to **`98.25 ms`** (`65.44 ms` in `timing_verify.json`, `power state not recorded`; repeat cached-Stage-A runs spanned `211.45–229.06 ms`; paper Table I ref `371.3 +/- 108.5 ms` on Xeon E3-1226 with different scope/undisclosed language) with exact discrete regression parity (`40/40` tests; continuous `float32` ray-grid tolerance `<= 1e-5`, [deviations.md](../docs/deviations.md) `D5`).

---

## 2. Corrections to Superseded Statements

| Item | Earlier Statement | Corrected Statement (Verified) | Evidence |
|---|---|---|---|
| **Baseline commit skew** | Unfiltered `Acc@20m = 17.45%` (`n_inliers` P@R=0.20 = `71.14%`) treated as current baseline | Archived CSVs came from stale `1a1d522` (`kept_ids=[2..8,15]`, `V_db = 1178`); canonical baseline uses paper classes `[2..9]` (`V_db = 1210`), yielding **`22.71% +/- 1.61%`** (`87.21% +/- 4.58%` P@R=0.20). GN fix had `0.00%` `Acc@20m` impact (`max Δerr = 1.48e-08 m`). | [accuracy_findings.md](../results/accuracy_findings.md), [canonical_numbers.json](../results/reference/canonical_numbers.json) |
| **Paper `85%` metric** | Compared unfiltered `Acc@20m` directly to paper `85%` | Paper `85%` within `20 m` is **filtered accuracy at a chosen PR operating point** (PDF p. 8), not unfiltered accuracy. | [paper_spec.md](../docs/paper_spec.md) |
| **Paper Table I timings** | Reported `"Few ms"` for `G_q` and `"< 200 ms"` total | Actual Table I (single core Xeon E3-1226 @ 3.30 GHz; language not stated): Blob `2.73 +/- 0.65 ms`, `G_q` **`337.39 +/- 92.81 ms`**, Walks `1.38 +/- 0.82 ms`, Match `7.30 +/- 4.51 ms`, Back-end `22.50 +/- 9.71 ms`, Total **`371.3 +/- 108.5 ms`** (compare Blob + `G_q` combined; boundary `UNKNOWN`). | [paper_spec.md](../docs/paper_spec.md) |
| **`R=0.30` P@R jump** | Listed `54.96%` and `66.5%` adjacent without warning | Closest-recall discrete `tau` selection evaluated `4/5` seeds below `0.30` (`R ≈ 0.27`); discrete `R=0.20` target actually hits **`24.45%`** recall (`6.44%` accepted), satisfying identity to `1.11e-16`. | [b2_operating_points.csv](../results/tables/b2_operating_points.csv), [accuracy_findings.md](../results/accuracy_findings.md) |
| **Fig. 5 citation & PR coords** | Cited `"Fig. 5"` for precision `~0.8–0.9+` | Fig. 5 shows RGB/depth/label images; PR curves are in **Fig. 6 & Fig. 7**, and numeric PR/PR-AUC coordinates are **`not provided`**. | [paper_spec.md](../docs/paper_spec.md), [q2a_paper_comparison.csv](../results/tables/q2a_paper_comparison.csv) |
| **Fig. 6c & 6e trends** | Claimed `"Yes"` match on `6c` (`5 m` best) & `6e` (`static > all`) | **6c disagrees** with paper `10 m` optimum (`5 m: 27.20%`, `10 m: 21.47%`, overlapping 95% CIs); **6e `static` (`21.06%`) ≈ `all` (`21.47%`)** over 5 seeds (`inconclusive` per paper, only `dynamic 0.18%` collapses). | [b4_ablation_5seed_summary.csv](../results/tables/b4_ablation_5seed_summary.csv), [accuracy_findings.md](../results/accuracy_findings.md) |
| **Query graph size (A8)** | Assumed `merge_dist = 10 m` gives `20–40` vertices | Measured `G_q` has mean **`63.53`**, median **`59.0`** (`9`–`182`), only **`18.58%`** in `20–40` and **`74.20%` > 40**. | [graph_stats_summary.json](../results/tables/graph_stats_summary.json) |
| **Timing & Stage B caveats** | Mixed 1f blob (`300.95 ms`) with 30f window; Stage B mixed class sets; `ablation_6c` had `119.5 s` sleep outlier | Controlled `bench_timing.py` separates `(b2)` cached vs `(b1)` 30f recomputed (`7446.63 ms` unpinned / `7181.30 ms` pinned); recorded battery throttling (`BatteryStatus=1`) caused `+60.5%` unpinned drift vs `0.57%` with `--pin-cpu 0`. | [timing_baseline_v2.json](../results/timing/timing_baseline_v2.json), [timing_baseline.json](../results/timing/timing_baseline.json) |

---

## 3. Accuracy Audit (5 Seeds x 872 Windows)

### Q1. Why is unfiltered accuracy `22.71%` instead of `85%`? (`confidence: high`)
1. **Metric-definition mismatch (`22.71%` unfiltered vs `85%` filtered operating point)**: When predictions are filtered by `n_inliers >= tau`, precision reaches **`95.49%`** at nominal `R=0.10` and **`87.21%`** at nominal `R=0.20` (discrete achieved `R_correct = 24.45%`, **`6.44%`** of queries accepted; `confidence: high`, [b2_operating_points.csv](../results/tables/b2_operating_points.csv)).
2. **Severe descriptor aliasing (`98.39%` false pairs at `<= 5 m`)**: Only **`1.61%`** of top-5 descriptor matches (`4.45` out of `304.06` matches/query) lie within `5 m` of GT (`10.34%` within `20 m`; median match offset `100.83 m`, Fig. 1b). Critically, **`39.01%`** of queries receive `< 3` GT-consistent matches (`14.72%` receive `0`), making 3-point RANSAC algebraically unable to find a true consensus ([q1d_aliasing.csv](../results/tables/q1d_aliasing.csv)).
3. **Centroid discretization shift (`6.70 m` > `5.0 m` RANSAC threshold)**: Nearest same-class `G_db` vertices sit **`6.70 m`** median (`18.72 m` p90) from GT query vertices (`91.03% <= 20 m`, i.e., `2 x merge_dist`, but only **`32.65% <= 5 m`**; [q1c_vertex_position_error.csv](../results/tables/q1c_vertex_position_error.csv)). Loosening `inlier_thresh_m` to `10 m` slightly raises unfiltered `Acc@20m` (`22.71% -> 25.67%`) at the cost of lower `n_inliers` PR AUC (`0.6347 -> 0.5927`; [c1_inlier_thresh_summary.csv](../results/tables/c1_inlier_thresh_summary.csv)). Meanwhile, camera-pose alignment itself is verified bug-free (`max pose diff = 0.0001 m`, [q1e_gt_alignment.csv](../results/tables/q1e_gt_alignment.csv)).
4. **Graph-size inverted-U & fragment noise**: Accuracy increases from `<20` (`3.17%`) and `20-40` (`13.21%`) to `41-60` (`26.78%`) and peaks at **`61-80` (`37.56%`, CI `[20.28%, 55.55%]`)**, then drops sharply at **`81+` (`13.18%`, CI `[7.48%, 20.18%]`)** across both Dev and Held-Out segments (Fig. 1a, [b1_graph_size_bins.csv](../results/tables/b1_graph_size_bins.csv)). Sensitivity `C2` shows raising `min_blob_px` from `500` to `1000` (`V_db = 1032`, `mean V_q = 52.8`) and `2000` (`V_db = 914`, `mean V_q = 43.8`) boosts `Acc@20m` to **`32.43%`** (`inl PR AUC = 0.7469`) and **`34.82%`** (`0.6928`) by pruning noisy small fragments ([c2_min_blob_px_summary.csv](../results/tables/c2_min_blob_px_summary.csv)).

<div class="fig-row">
  <div class="fig-box">
    <img src="../results/figures/q1b_graph_size_vs_acc.png" alt="Q1b Graph Size vs Accuracy" />
    <div class="cap"><strong>Fig. 1a:</strong> Accuracy vs. <code>G_q</code> vertex count (peak 61–80; <a href="../results/figures/q1b_graph_size_vs_acc.png">q1b_graph_size_vs_acc.png</a>).</div>
  </div>
  <div class="fig-box">
    <img src="../results/figures/q1d_aliasing_hist.png" alt="Q1d Descriptor Aliasing" />
    <div class="cap"><strong>Fig. 1b:</strong> GT-consistent matches/query (39.01% &lt; 3 at &le;5 m; <a href="../results/figures/q1d_aliasing_hist.png">q1d_aliasing_hist.png</a>).</div>
  </div>
</div>

### Q2. Do PR curves match the paper, and where do they differ? (`confidence: medium`)
Under `s <= t_c` (RMS inlier residual), our PR curve fails to climb at low recall (**`0.1952`** PR AUC over correct queries; **`0.0446`** over all queries; `16.71%` at `R=0.20`, Fig. 2a). Filtering by `n_inliers >= tau` recovers a paper-like descending PR curve under `Recall = TP/(TP+FN)` (**`0.6347`** anchored / **`0.6288`** discrete PR AUC; **`87.21%`** at `R=0.20`), whereas under `Recall = TP/N_all` recall caps at `22.71%` (`28.16%` at `R=0.20`, **`0.1440`** PR AUC). Across 5-seed ablations (Fig. 2b, [b4_ablation_5seed_summary.csv](../results/tables/b4_ablation_5seed_summary.csv)): **6a** matches (`n=200, m=3` `27.52% +/- 1.48% [18.44%, 37.16%]` highest), **6b** matches direction (`L=30: 21.47% +/- 1.42% [14.13%, 29.59%]` vs `L=15: 16.44% +/- 2.15% [10.68%, 22.93%]`, overlapping CIs), **6c** disagrees (`5m: 27.20% +/- 0.93% [16.79%, 38.49%]` > `10m: 21.47%` > `20m: 6.61% +/- 0.70% [4.45%, 8.94%]`, `5m`/`10m` CIs overlap), and **6e** is inconclusive between `static` (`21.06% +/- 0.50% [13.85%, 28.40%]`) and `all` (`21.47%`) while `dynamic` collapses (`0.18% +/- 0.30% [0.00%, 0.55%]`). Exact paper curve points remain unavailable (`confidence: medium`).

<div class="fig-row">
  <div class="fig-box">
    <img src="../results/figures/q2a_pr_curves.png" alt="Q2a PR Curves" />
    <div class="cap"><strong>Fig. 2a:</strong> PR curves for <code>n_inliers</code> vs. <code>s &le; t_c</code> (<a href="../results/figures/q2a_pr_curves.png">q2a_pr_curves.png</a>).</div>
  </div>
  <div class="fig-box">
    <img src="../results/figures/q2b_ablations.png" alt="Q2b Ablations" />
    <div class="cap"><strong>Fig. 2b:</strong> Ablations 6a, 6b, 6c, 6e (<a href="../results/figures/q2b_ablations.png">q2b_ablations.png</a>; CIs in <a href="../results/tables/b4_ablation_5seed_summary.csv">b4_ablation_5seed_summary.csv</a>).</div>
  </div>
</div>

### Q3. Why does `n_inliers` outperform RMS residual `-s`? (`confidence: high`)
Unweighted `-s` anti-predicts correctness globally (`AUROC = 0.451`, `PR AUC = 0.195`) because **`50.69%`** of wrong queries fall in `n_inliers = 3..5`, where 6-DoF rigid fits overfit aliased triples (`median s = 1.96 m` at `n_inliers=3` vs `3.08 m` at `>=13`; Fig. 3a–b). Within fixed `n_inliers` bins ([b6_within_bin_auroc_s.csv](../results/tables/b6_within_bin_auroc_s.csv)), `-s` shows modest **positive** discrimination once `n_inliers >= 6` (`6-9`: **`0.5433 [0.5051, 0.5775]`**; `10+`: **`0.5843 [0.5070, 0.6606]`** vs `3`: `0.3348 [0.2001, 0.5653]`), proving global `0.451` is Simpson's-paradox confounding by consensus size. On Held-Out frames (`j=480..900`, Fig. 3c), `n_inliers` maintains `0.828` AUROC / `0.671` PR AUC (caveat: **`25.65%`**, `108/421` Held-Out poses sit within `20 m` of a Dev pose, min `0.16 m`; [b5_selection_leakage.json](../results/tables/b5_selection_leakage.json)).

| Confidence Variant | Full AUROC | Full PR AUC | Full P@R=0.20 | Held-Out AUROC (`j=480..900`) | Held-Out PR AUC | Held-Out P@R=0.20 |
|---|---:|---:|---:|---:|---:|---:|
| **`inlier_count (n_inliers)`** | **`0.799`** | **`0.635`** | **`87.21%`** | **`0.828`** | **`0.671`** | **`93.26%`** |
| `rms_with_min_inliers (-s, k_min=8 Dev)` | — | — | — | `0.752` | `0.385` | `63.93%` |
| `inlier_ratio` | `0.654` | `0.295` | `35.13%` | `0.643` | `0.257` | `31.14%` |
| `rms_all_matches (-rms_all)` | `0.508` | `0.225` | `25.00%` | `0.549` | `0.222` | `26.81%` |
| `mean_inlier_dist (-mean)` | `0.457` | `0.198` | `23.50%` | `0.453` | `0.184` | `22.06%` |
| `rms_inliers_only (-s, k_min=3)` | `0.451` | `0.195` | `23.44%` | `0.448` | `0.181` | `21.81%` |

<div class="fig-row">
  <div class="fig-box">
    <img src="../results/figures/q3b_score_distributions.png" alt="Q3b Score Distributions" />
    <div class="cap"><strong>Fig. 3a:</strong> Correct vs. wrong confidence score distributions (<a href="../results/figures/q3b_score_distributions.png">q3b_score_distributions.png</a>).</div>
  </div>
  <div class="fig-box">
    <img src="../results/figures/q3c_rms_vs_inliers.png" alt="Q3c RMS vs Inliers" />
    <div class="cap"><strong>Fig. 3b:</strong> Wrong fits cluster at low <code>n_inliers</code> &amp; low <code>s</code> (<a href="../results/figures/q3c_rms_vs_inliers.png">q3c_rms_vs_inliers.png</a>).</div>
  </div>
</div>
<div class="fig-row single">
  <div class="fig-box">
    <img src="../results/figures/q3d_heldout_pr.png" alt="Q3d Held-Out PR" />
    <div class="cap"><strong>Fig. 3c:</strong> Held-Out trajectory PR comparison (<code>n_inliers</code> leads all variants; <a href="../results/figures/q3d_heldout_pr.png">q3d_heldout_pr.png</a>).</div>
  </div>
</div>

---

## 4. Runtime Optimization & Verification Summary

Fresh-checkout verification passed `pytest` (`40/40`, `1.20 s`), `scripts/performance/regression_gate.py` (`brute_force=EXACT`, `desc=EXACT`, `match=EXACT`, `inliers=EXACT`; `max_pose_diff=0.00e+00` with warm `.seq_cache.pkl`, `max_blob_diff=4.45e-06` live; cold-cache `float32` continuous parity within `rtol=1e-5, atol=1e-5`: `max_pose_diff=1.92e-05`, documented in [deviations.md](../docs/deviations.md) `D5`), and 5-seed evaluation (`Acc@20m = 22.71%`, `P@R=0.20 = 87.21%`, `max_err_diff = 0.00e+00 m` warm cache, `6.82e-06 m` cold cache; [numbers.json](../results/numbers.json)). **Measurement protocol & caveats**: local single-thread benchmarks ran on `Intel(R) Core(TM) Ultra 7 155H` with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`, `--pin-cpu 0`, `--skip-recomputed`, cached Stage A path (`1f blob + (b2) cached G_q + walks + match + Stage A`). While `timing_baseline_v2.json` recorded battery (`BatteryStatus=1, 44%`), **`power state is not recorded`** in [timing_after.json](../results/timing/timing_after.json) (**`98.25 ms`**), [timing_verify.json](../results/timing/timing_verify.json) (**`65.44 ms`**, `1.50x` difference), [timing_after_full_b1.json](../results/tables/timing_after_full_b1.json) (`63.01 ms`), or `timing_baseline.json`; two subsequent cached-Stage-A runs ranged **`211.45–229.06 ms`**, and `float32` vs `float64` ray grids was inconclusive (`+7.04 ms` total mean / `+9.45 ms` blob mean within `~16–18 ms` noise; `float32` kept, not a speedup). Stage B remains **`8136.92 ms`** ([d3_stage_b_timing.json](../results/tables/d3_stage_b_timing.json)), and unpinned `(b1)` runs showed `+60.5%` thermal drift (`0.57%` once pinned in [timing_baseline_v2.json](../results/timing/timing_baseline_v2.json)). Direct comparison to Paper Table I (`371.3 +/- 108.5 ms`) is caveat-bound: paper hardware differs (single core Xeon E3-1226 @ 3.30 GHz), implementation language is not stated, and per-frame vs multi-frame `G_q` merging scope between `(a)` and `(b)` is `UNKNOWN`, so stages `(a)` and `(b2)` must be evaluated combined against Paper `(a)+(b)`.

| Stage | Unpinned Baseline (power n/r) | Pinned Baseline (`v2`, battery) | Optimized (`timing_after`, power n/r) | Verify Run (`timing_verify`, power n/r) | Internal Speedup (`after vs v2`) | Paper Table I (Xeon 3.3 GHz, lang. not stated) | Scope & Bottleneck Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **(a) Blob extraction (1f)** | `269.56 ms` | `179.66 ms` | **`50.38 ms`** | `29.66 ms` | `3.57x` | `2.73 +/- 0.65 ms` | Compare `(a)+(b2)` combined vs Paper `(a)+(b)`; 8x Python/OpenCV dispatch + `partition` |
| **(b2) `G_q` 30f `[cached]`** | `40.55 ms` | `27.59 ms` | **`17.76 ms`** | `14.65 ms` | *(untouched)* | `337.39 +/- 92.81 ms` | Pre-cached blobs (uncached `(b1)` = `843.97 ms`); Table I includes iterative merging |
| **(c) Random walks (`G_q`)** | `99.46 ms` | `56.18 ms` | **`11.61 ms`** | `8.58 ms` | `4.84x` | `1.38 +/- 0.82 ms` | Vectorized `np.unique` Python/NumPy overhead (hardware/language/scope differ) |
| **(d) Matching (`DbIndex`)** | `250.98 ms` | `108.51 ms` | **`6.58 ms`** | `4.71 ms` | `16.49x` | `7.30 +/- 4.51 ms` | Sparse CSR intersection (hardware/language/scope differ) |
| **(e) Stage A (`RANSAC+GN`)** | `320.01 ms` | `131.52 ms` | **`11.92 ms`** | `7.84 ms` | `11.03x` | `22.50 +/- 9.71 ms` | Batched Umeyama + GN (hardware/language/scope differ) |
| **Total Cached Stage A** | **`980.56 ms`** | **`503.48 ms`** | **`98.25 ms`** | **`65.44 ms`** | **`5.12x`** (`9.98x` vs unpinned) | **`371.3 +/- 108.5 ms`** | Caveat-bound ref (`power state not recorded`; repeat runs `211.45–229.06 ms`; Xeon E3-1226) |

---

## 5. Limitations and Open Questions (`UNKNOWN` Items)

- **Paper specifications still `UNKNOWN` ([paper_spec.md](../docs/paper_spec.md))**: official repo `ethz-asl/x-view` has only a placeholder `README.md`. Omitted from `arXiv:1709.09905v3`: exact formula & units for consensus score `s` and `t_c` grid; numeric `edge_radius_m`, `min_blob_px`, `max_depth_m`, and connectivity (`4` vs `8`); `top_k`, `ransac_iters`, `inlier_thresh_m`, and GN/pose-graph weights `Omega_i`; PR recall denominator (`TP/(TP+FN)` vs `TP/N_all`) and Fig. 6/7 numeric curve coordinates (`not provided`).
- **Evaluation & hardware caveats**: `data/synthia/` contains only `SYNTHIA-SEQS-04-SUMMER` (`25.65%` Held-Out poses revisit within `20 m` of Dev); power state was not recorded in `timing_after.json` (`98.25 ms`), `timing_verify.json` (`65.44 ms`, `1.50x` clock variance), or `timing_after_full_b1.json` (`63.01 ms`), and recent repeat cached-Stage-A runs spanned `211.45–229.06 ms`.

---

## 6. Proposed Next Steps

1. **Digitize Fig. 6 & Fig. 7** into [paper_figure_template.csv](../results/tables/paper_figure_template.csv) to enable direct numeric curve-overlay comparison.
2. **Adopt `n_inliers` (or combined `n_inliers` + `-s`)** as the primary PR confidence score and evaluate `min_blob_px = 1000` + `max_depth_m` sweeps on a second SYNTHIA sequence (e.g. Seq 02 / 05) to eliminate single-sequence revisit bias.
3. **Optional compiled kernels**: Port `extract_blobs` (single-pass fused label + `std::nth_element`) and `random_walk_descriptors` to C++ (`pybind11`)/Cython (or pin `numpy <= 2.4` for Numba), plus add analytical SE(3) Jacobians to Stage B (`8136.92 ms`).
