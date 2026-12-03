# Single-Thread Timing (`timing_after_r2.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 50.06 | 7.20 | 50.83 | 59.70 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 18.10 | 6.24 | 17.58 | 28.75 |
| (c) Random-walk descriptors (G_q) | 11.43 | 5.64 | 11.28 | 22.19 |
| (d) Descriptor matching (DbIndex) | 6.43 | 2.98 | 5.97 | 11.68 |
| (e) Stage A back-end (RANSAC+GN) | 11.75 | 5.66 | 9.54 | 23.41 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 97.77 | 21.13 | 93.45 | 137.05 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
