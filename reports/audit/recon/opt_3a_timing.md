# Single-Thread Timing (`opt_3a_timing.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 280.37 | 59.15 | 268.16 | 372.35 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 45.99 | 18.13 | 47.54 | 75.90 |
| (c) Random-walk descriptors (G_q) | 108.78 | 65.06 | 116.15 | 230.05 |
| (d) Descriptor matching (DbIndex) | 278.71 | 150.22 | 287.45 | 511.58 |
| (e) Stage A back-end (RANSAC+GN) | 24.91 | 9.73 | 24.28 | 44.58 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 738.76 | 259.51 | 763.47 | 1166.03 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
