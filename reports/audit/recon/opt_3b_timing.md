# Single-Thread Timing (`opt_3b_timing.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 58.75 | 25.29 | 47.58 | 108.79 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 23.31 | 13.45 | 21.68 | 50.72 |
| (c) Random-walk descriptors (G_q) | 46.36 | 31.27 | 38.27 | 119.48 |
| (d) Descriptor matching (DbIndex) | 139.97 | 93.77 | 114.36 | 299.42 |
| (e) Stage A back-end (RANSAC+GN) | 13.97 | 8.31 | 10.79 | 31.86 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 282.35 | 150.62 | 235.54 | 610.68 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
