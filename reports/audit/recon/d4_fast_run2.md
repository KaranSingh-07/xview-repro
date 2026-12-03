# Single-Thread Timing (`d4_fast_run2.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 177.55 | 41.87 | 174.65 | 238.02 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 27.60 | 9.08 | 28.11 | 41.24 |
| (c) Random-walk descriptors (G_q) | 57.57 | 32.98 | 50.63 | 124.37 |
| (d) Descriptor matching (DbIndex) | 109.91 | 52.88 | 108.89 | 211.94 |
| (e) Stage A back-end (RANSAC+GN) | 129.42 | 22.83 | 123.99 | 171.87 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 502.04 | 129.97 | 496.47 | 751.09 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
| Combined [1f blob + (b2) cached G_q] | 203.58 | 49.03 | 202.59 | 276.37 |
|   blob sub: backproject | 25.63 | 4.63 | 27.39 | 29.77 |
|   blob sub: morphology (dilate+erode) | 19.24 | 4.78 | 19.46 | 25.72 |
|   blob sub: connectedComponentsWithStats | 10.91 | 2.08 | 11.45 | 13.38 |
|   blob sub: 3D medians loop | 108.69 | 39.06 | 98.74 | 166.51 |
|   blob sub: sum of 4 sub-stages | 164.46 | 45.61 | 153.83 | 222.20 |
|   G_q sub: vertex merging (_find_or_create_vertex) | 17.57 | 8.03 | 14.30 | 28.48 |
|   G_q sub: edge construction (_add_edges_for_frame) | 5.32 | 1.37 | 5.17 | 7.32 |
|   G_q sub: transform + obs bookkeeping | 4.44 | 1.38 | 4.42 | 7.22 |
|   G_q sub: wrapped total | 27.33 | 10.56 | 22.84 | 43.02 |
