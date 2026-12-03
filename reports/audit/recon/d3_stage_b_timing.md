# Single-Thread Timing (`d3_stage_b_timing.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 196.03 | 51.85 | 199.64 | 268.44 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 29.57 | 11.68 | 29.35 | 52.18 |
| (c) Random-walk descriptors (G_q) | 60.63 | 34.22 | 56.40 | 124.35 |
| (d) Descriptor matching (DbIndex) | 143.93 | 82.19 | 124.29 | 314.99 |
| (e) Stage A back-end (RANSAC+GN) | 192.42 | 92.98 | 152.33 | 415.63 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 622.57 | 217.04 | 578.44 | 1032.39 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
| (f) Stage B back-end (RANSAC+pose_graph) | 8136.92 | 3600.69 | 7243.71 | 15359.39 |
| (f2) Stage B pose_graph_optimize only | 8310.59 | 4207.01 | 7058.35 | 16613.55 |
| Total [Stage B, incremental 1f blob + (b2) cached G_q] | 8567.07 | 3698.85 | 7651.47 | 15993.54 |
