# Single-Thread Timing (`timing_after_full_b1.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 29.35 | 2.32 | 29.85 | 32.20 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | 843.97 | 58.25 | 844.31 | 924.23 |
| (b2) G_q 30-frame [blobs CACHED] | 14.01 | 4.98 | 14.08 | 21.59 |
| (c) Random-walk descriptors (G_q) | 7.95 | 3.75 | 8.03 | 14.37 |
| (d) Descriptor matching (DbIndex) | 4.40 | 1.92 | 4.33 | 7.68 |
| (e) Stage A back-end (RANSAC+GN) | 7.31 | 2.97 | 6.46 | 12.44 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 63.01 | 13.30 | 60.47 | 85.14 |
| Total [Stage A, full 30f recomputed (b1) G_q] | 863.63 | 59.77 | 871.48 | 940.65 |
