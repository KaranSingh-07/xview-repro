# Single-Thread Timing (`opt_3d_timing.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 63.79 | 28.20 | 49.56 | 110.63 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 26.63 | 19.33 | 18.43 | 63.49 |
| (c) Random-walk descriptors (G_q) | 15.98 | 13.11 | 10.56 | 45.47 |
| (d) Descriptor matching (DbIndex) | 9.40 | 7.84 | 6.11 | 27.22 |
| (e) Stage A back-end (RANSAC+GN) | 15.70 | 11.97 | 11.03 | 42.32 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 131.49 | 74.92 | 95.36 | 278.18 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
