# Runtime Optimization Summary: Baseline vs. Optimized vs. Paper Table I Reference

All local benchmarks ran single-threaded (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`) on `Intel(R) Core(TM) Ultra 7 155H` over the fixed 30 query windows in [`bench_windows.json`](../reference/bench_windows.json) (`3` warm-up + `30` timed windows, `G_db` `V=1210, E=9102`). Optimized timings use `--pin-cpu 0 --skip-recomputed` along the **cached Stage A path** ([`timing_after.json`](timing_after.json), `power state not recorded`; `0.49%` run-to-run difference vs. repeat run `97.77 ms`; `timing_baseline_v2.json` recorded Battery `BatteryStatus=1, 44%`, while `timing_baseline.json`, `timing_after.json`, `timing_verify.json`, and `timing_after_full_b1.json` have **`power state not recorded`**). Across two subsequent cached-Stage-A runs under the same protocol (`--pin-cpu 0 --skip-recomputed`), total latency ranged from **`211.45 ms` to `229.06 ms`** (mean `220.25 ms`, `power state not recorded`), and `float32` vs. `float64` ray-grid back-projection was **inconclusive for speed** (`+7.04 ms` total mean / `+9.45 ms` 1-frame blob mean; `+1.24 ms` median, within `~16–18 ms` run-to-run variance; `float32` kept as deviation `D5`, not a speedup).

**Paper Table I Caveats (`arXiv:1709.09905v3`, `371.3 +/- 108.5 ms`)**: Paper timings were measured on different hardware (single core of an `Intel Xeon E3-1226 @ 3.30 GHz`), the paper's implementation language is **not stated**, and Table I reports means/stds *"per frame"* where `G_q` construction includes iteratively matching and merging frames into `G_q` and the exact split of 3D centroiding between `(a)` blob extraction and `(b)` `G_q` construction is `UNKNOWN` ([`paper_spec.md`](../../docs/paper_spec.md)). Accordingly, stages `(a)` and `(b)` should be compared **combined** (`(a) + (b)` = `340.12 ms` in Table I) rather than 1-to-1, noting our `(b2)` column uses pre-cached blobs while uncached `(b1)` 30-frame recomputed takes `843.97 ms` in [`timing_after_full_b1.json`](../tables/timing_after_full_b1.json) (`7181.30 ms` in `timing_baseline_v2.json`).

## 1. Final Per-Stage Timing Comparison

| Stage | Unpinned Baseline (`ms`, power n/r) | Pinned Baseline (`v2`, `ms`, battery) | Optimized After (`ms`, power n/r) | Internal Speedup (`vs v2` / `vs unpinned`) | Paper Table I (`ms`, Xeon E3-1226, language not stated) | Scope & Comparison Notes |
|---|---:|---:|---:|---:|---:|---|
| **(a) Blob extraction (1 frame)** | `269.56` | `179.66` | **`50.38`** | `3.57x` / `5.35x` | `2.73` | Compare `(a)+(b)` combined; centroiding/merging split in Table I is `UNKNOWN` |
| **(b2) `G_q` 30-frame `[cached blobs]`** | `40.55` | `27.59` | **`17.76`** *(unmodified)* | — | `337.39` | Uses pre-cached blobs (Paper Table I includes iterative frame merging) |
| **(c) Random walks (`G_q`)** | `99.46` | `56.18` | **`11.61`** | `4.84x` / `8.57x` | `1.38` | Different hardware/language/scope (`power state not recorded`) |
| **(d) Descriptor matching (`DbIndex`)** | `250.98` | `108.51` | **`6.58`** | `16.49x` / `38.14x` | `7.30` | Different hardware/language/scope (`power state not recorded`) |
| **(e) Stage A back-end (`RANSAC+GN`)** | `320.01` | `131.52` | **`11.92`** | `11.03x` / `26.85x` | `22.50` | Different hardware/language/scope (`power state not recorded`) |
| **Total (Cached Incremental Stage A)** | **`980.56`** | **`503.48`** | **`98.25`** | **`5.12x` / `9.98x`** | **`371.30`** | Caveat-bound (`power state not recorded`; repeat runs `211.45–229.06 ms`; Xeon E3-1226) |
| *(b1) `G_q` 30-frame `[blobs RECOMPUTED]`* | `7446.63` | `7181.30` | **`843.97`** | `8.51x` / `8.82x` | *(incl. above)* | `863.63 ms` total uncached ([`timing_after_full_b1.json`](../tables/timing_after_full_b1.json)) |

*(Note: In [`timing_after_full_b1.json`](../tables/timing_after_full_b1.json) — power state not recorded — unsoaked cached Stage A recorded `63.01 ms`: `29.35 / 14.01 / 7.95 / 4.40 / 7.31 ms`.)*

## 2. Per-Stage Commit Progress

| Stage Optimized | `before_ms` (`v2`) | `after_ms` (stage isolated) | Stage Speedup | Total After Commit (`ms`) | Commit |
|---|---:|---:|---:|---:|---|
| `backend_stage_a` | `131.52` | `24.91` | `5.28x` | `738.76` | `5fd482c` |
| `blob_extraction` | `179.66` | `58.75` | `3.06x` | `282.35` | `7cdc44a` |
| `descriptor_matching` | `108.51` | `14.78` | `7.34x` | `288.11` | `6f4c2da` |
| `random_walks` | `56.18` | `15.98` | `3.52x` | `131.49` | `1985d00` |

## 3. Correctness & Regression Gate Summary ([`regression_gate.py`](../../scripts/performance/regression_gate.py))

- **Pytest suite**: `40 passed in 1.52s` (`40/40`).
- **`DbIndex` vs `brute_force_match`**: **Bit-exact** `(q_idx, db_idx)` and `score` (`rtol=1e-12`).
- **30 Benchmark Windows (`seed=0`)**:
  - `q_desc` & `db_desc`: **exact `int8` equality**.
  - `match`: **exact** `(q_idx, db_idx)` & `score` equality.
  - `Stage A`: **exact** `n_inliers` & `inlier_mask`, `max_pose_diff = 0.00e+00 m`, `max_s_diff = 0.00e+00` (warm `.seq_cache.pkl`; cold-cache `float32` continuous parity within `rtol=1e-5, atol=1e-5`).
  - `extract_blobs`: **exact** `class_id` & `area_px`, `max_blob_diff = 4.45e-06 m` (`~4.45 um` float32 vs float64 precision).
- **Full 5-Seed Uncached Run (`seeds 0..4 × 872 = 4,360` queries live from raw images)**:
  - `Acc@20m = 22.71%`, `n_inliers P@R=0.20 = 87.21%`, `inl PR AUC = 0.6288`, `-s PR AUC = 0.0444`.
  - Exact `n_inliers` match across all `4,360` queries; `max_err_diff = 6.82e-06 m`.

## 4. Remaining Optimization Bottlenecks & Compiled-Extension Options

Because Paper Table I (`371.30 ms`) ran on different hardware (`Xeon E3-1226 @ 3.30 GHz`), uses an undisclosed implementation language, and leaves the stage boundary between `(a)` blob extraction and `(b)` `G_q` construction `UNKNOWN` (requiring `(a)+(b)` combined comparison, while `(b2)` uses pre-cached blobs vs. `843.97 ms` uncached `(b1)`), direct per-stage ratios are not like-for-like. Within our Python implementation, two stages remain clear targets for future native acceleration:

1. **Blob Extraction (`50.38 ms` in `timing_after.json`, `power state not recorded`)**:
   - *Reason*: OpenCV `cv2.compare`, `cv2.morphologyEx`, and `cv2.connectedComponentsWithStats` are invoked 8 times sequentially across `760 × 1280` images from Python, and 3D medians copy non-contiguous ROI masks into temporary arrays before sorting (`~15–20` components/frame). Also `numba` is incompatible with `numpy 2.4.3`.
   - *Optimization option*: Replace the per-class Python loop with a fused compiled extension (`pybind11`/Cython) that computes connected components and in-place partial selection (`nth_element`) over `(x, y, z)` in a single pass.
2. **Random-Walk Descriptors (`11.61 ms` in `timing_after.json`, `power state not recorded`)**:
   - *Reason*: Per-vertex `np.unique` + `np.sort` deduplication over `63 × 1000` walks incurs NumPy Python dispatch overhead and batch index allocations.
   - *Optimization option*: Move random-walk sampling and uniqueness deduplication over CSR adjacency into a compiled extension (`pybind11`/Cython) with a small reusable hash/bitset buffer.
