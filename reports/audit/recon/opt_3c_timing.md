# Single-Thread Timing (`opt_3c_timing.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 99.14 | 19.35 | 102.95 | 119.55 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 44.99 | 18.01 | 46.98 | 67.72 |
| (c) Random-walk descriptors (G_q) | 105.60 | 64.44 | 101.26 | 219.60 |
| (d) Descriptor matching (DbIndex) | 14.78 | 8.05 | 13.56 | 29.98 |
| (e) Stage A back-end (RANSAC+GN) | 23.59 | 10.16 | 22.91 | 41.64 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 288.11 | 103.16 | 277.96 | 457.57 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
