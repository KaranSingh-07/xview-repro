# Single-Thread Timing (`d4_fast_run1.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 181.78 | 42.95 | 175.22 | 263.77 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 27.59 | 8.99 | 28.12 | 40.83 |
| (c) Random-walk descriptors (G_q) | 54.79 | 26.52 | 54.30 | 100.92 |
| (d) Descriptor matching (DbIndex) | 107.12 | 43.35 | 111.47 | 170.60 |
| (e) Stage A back-end (RANSAC+GN) | 133.63 | 22.21 | 130.22 | 172.23 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 504.91 | 103.49 | 487.73 | 653.91 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
| Combined [1f blob + (b2) cached G_q] | 201.42 | 50.23 | 198.10 | 289.90 |
|   blob sub: backproject | 28.13 | 4.63 | 29.89 | 33.98 |
|   blob sub: morphology (dilate+erode) | 19.27 | 3.62 | 19.09 | 24.86 |
|   blob sub: connectedComponentsWithStats | 11.13 | 2.23 | 11.56 | 13.93 |
|   blob sub: 3D medians loop | 112.12 | 34.20 | 113.42 | 177.86 |
|   blob sub: sum of 4 sub-stages | 170.64 | 37.27 | 174.12 | 236.06 |
|   G_q sub: vertex merging (_find_or_create_vertex) | 16.87 | 6.74 | 16.52 | 26.91 |
|   G_q sub: edge construction (_add_edges_for_frame) | 5.20 | 1.32 | 5.22 | 7.03 |
|   G_q sub: transform + obs bookkeeping | 4.31 | 1.22 | 4.24 | 6.13 |
|   G_q sub: wrapped total | 26.37 | 9.07 | 25.76 | 40.83 |
