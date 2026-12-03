# Single-Thread Timing (`timing_verify.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 29.66 | 2.57 | 29.58 | 34.25 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 14.65 | 5.47 | 14.79 | 22.47 |
| (c) Random-walk descriptors (G_q) | 8.58 | 4.21 | 8.73 | 15.66 |
| (d) Descriptor matching (DbIndex) | 4.71 | 2.23 | 4.35 | 8.59 |
| (e) Stage A back-end (RANSAC+GN) | 7.84 | 3.11 | 6.98 | 13.67 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 65.44 | 14.55 | 62.51 | 90.59 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
