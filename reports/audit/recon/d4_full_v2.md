# Single-Thread Timing (`d4_full_v2.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 256.36 | 95.64 | 261.85 | 383.13 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | 7181.30 | 2429.33 | 7593.86 | 10590.31 |
| (b2) G_q 30-frame [blobs CACHED] | 40.09 | 23.13 | 37.83 | 72.05 |
| (c) Random-walk descriptors (G_q) | 90.84 | 68.66 | 57.43 | 222.48 |
| (d) Descriptor matching (DbIndex) | 228.90 | 156.94 | 209.48 | 512.08 |
| (e) Stage A back-end (RANSAC+GN) | 294.32 | 127.00 | 330.89 | 435.85 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 910.50 | 414.37 | 868.91 | 1546.86 |
| Total [Stage A, full 30f recomputed (b1) G_q] | 7795.36 | 2655.85 | 8101.18 | 11435.17 |
| (f) Stage B back-end (RANSAC+pose_graph) | 15288.03 | 7883.98 | 18172.66 | 26306.29 |
| (f2) Stage B pose_graph_optimize only | 15000.71 | 7794.05 | 17848.81 | 25917.70 |
| Total [Stage B, incremental 1f blob + (b2) cached G_q] | 15904.21 | 8128.48 | 19066.40 | 27298.87 |
| Combined [1f blob + (b2) cached G_q] | 305.84 | 101.90 | 321.59 | 456.31 |
|   blob sub: backproject | 40.54 | 10.67 | 43.77 | 55.02 |
|   blob sub: morphology (dilate+erode) | 27.67 | 8.40 | 32.01 | 36.69 |
|   blob sub: connectedComponentsWithStats | 19.53 | 6.34 | 21.90 | 26.57 |
|   blob sub: 3D medians loop | 163.20 | 64.60 | 151.93 | 264.44 |
|   blob sub: sum of 4 sub-stages | 250.93 | 83.30 | 254.38 | 371.03 |
|   G_q sub: vertex merging (_find_or_create_vertex) | 26.91 | 15.24 | 24.22 | 53.34 |
|   G_q sub: edge construction (_add_edges_for_frame) | 8.36 | 3.38 | 9.16 | 13.47 |
|   G_q sub: transform + obs bookkeeping | 6.89 | 3.01 | 7.46 | 11.68 |
|   G_q sub: wrapped total | 42.16 | 21.33 | 40.98 | 78.50 |
