# Timing Baseline v2 (`baseline-v1`, `SYNTHIA-SEQS-04-SUMMER`)

- **Hardware / OS State**: `Intel(R) Core(TM) Ultra 7 155H` (`16C/22L`), `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`, **Battery (`BatteryStatus=1`, `Acer` power plan)**.
- **Windows**: 3 warm-up + 30 timed (`../reference/bench_windows.json`), `G_db` `V=1210, E=9102`.
- **Repeatability Finding**: Running unmodified `bench_timing.py` back-to-back on battery with `(b1) 30f recomputed` (~3 min/run thermal soak) drifted **`+60.5%` (`660.5 -> 1059.9 ms`)** due to turbo-to-throttle/E-core scaling. Pinning to CPU 0 (`--pin-cpu 0`) and separating cached Stage A (`--skip-recomputed`, ~70s/run) achieved **`0.57%` total drift** (`504.91` vs `502.04 ms`) and **`4.94%` max stage drift (< 10% threshold)**.

## 1. Reproducible Cached Stage A + Sub-Timer Breakdown (`--pin-cpu 0 --skip-recomputed`, Mean of Run 1 & Run 2)

| Stage / Sub-Timer | Run 1 (ms) | Run 2 (ms) | Avg Mean (ms) | Share of Total | Diff (%) |
|---|---:|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 181.78 | 177.55 | 179.66 | 35.7% | 2.35% |
|   - sub: backproject | 28.13 | 25.63 | 26.88 | 5.3% | 9.32% |
|   - sub: morphology (dilate+erode) | 19.27 | 19.24 | 19.25 | 3.8% | 0.14% |
|   - sub: connectedComponentsWithStats | 11.13 | 10.91 | 11.02 | 2.2% | 1.97% |
|   - sub: 3D medians loop | 112.12 | 108.69 | 110.40 | 21.9% | 3.11% |
| (b2) G_q 30-frame [blobs CACHED] | 27.59 | 27.60 | 27.59 | 5.5% | 0.04% |
|   - sub: vertex merging (`_find_or_create_vertex`) | 16.87 | 17.57 | 17.22 | 3.4% | 4.12% |
|   - sub: edge construction (`_add_edges_for_frame`) | 5.20 | 5.32 | 5.26 | 1.0% | 2.27% |
|   - sub: transform + obs bookkeeping | 4.31 | 4.44 | 4.37 | 0.9% | 3.01% |
| Combined contiguous `[1f blob + (b2) cached G_q]` | 201.42 | 203.58 | 202.50 | 40.2% | 1.07% |
| (c) Random-walk descriptors (`G_q`) | 54.79 | 57.57 | 56.18 | 11.2% | 4.94% |
| (d) Descriptor matching (`DbIndex`) | 107.12 | 109.91 | 108.51 | 21.6% | 2.57% |
| (e) Stage A back-end (`RANSAC + GN`) | 133.63 | 129.42 | 131.52 | 26.1% | 3.20% |
| **Total Cached Incremental Stage A `(a)+(b2)+(c)+(d)+(e)`** | 504.91 | 502.04 | 503.48 | 100.0% | 0.57% |

## 2. Uncached 30-Frame `G_q` (`(b1)`) & Stage B Pose-Graph (`(f)`) Timings

| Stage / Variant | Source | Mean (ms) | Median (ms) | p95 (ms) |
|---|---|---:|---:|---:|
| `(b1)` `G_q` 30-frame [blobs RECOMPUTED] | `d4_full_v2` (`pin_cpu=0`, soaked) | 7181.30 | 7593.86 | 10590.31 |
| Total Stage A [full 30f recomputed `(b1)`] | `d4_full_v2` (`pin_cpu=0`, soaked) | 7795.36 | 8101.18 | 11435.17 |
| `(f)` Stage B back-end (`RANSAC + pose_graph`) | `d3_stage_b` (`pin_cpu=0`, unsoaked) | 8136.92 | 7243.71 | 15359.39 |
| `(f)` Stage B back-end (`RANSAC + pose_graph`) | `d4_full_v2` (`pin_cpu=0`, soaked) | 15288.03 | 18172.66 | 26306.29 |
| Total Stage B [incremental cached] | `d3_stage_b` (`pin_cpu=0`, unsoaked) | 8567.07 | 7651.47 | 15993.54 |
| Paper Table I Reference (`Xeon E3-1226 @ 3.30GHz`, language not stated) | `arXiv:1709.09905v3` Table I | 371.30 | — | — |

*(Scope caveat: Paper Table I hardware differs — single core Xeon E3-1226 @ 3.30 GHz — implementation language is not stated, and its timing split between per-frame blob extraction [`2.73 ms`] and `G_q` construction [`337.39 ms`] is `UNKNOWN`, so `(a)` and `(b)` should be compared combined rather than 1-to-1.)*
