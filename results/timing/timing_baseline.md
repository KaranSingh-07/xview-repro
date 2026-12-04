# Baseline Single-Thread Timing (`timing_baseline.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (unpinned, power state not recorded)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`../reference/bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 269.56 | 87.27 | 291.51 | 374.61 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | 7446.63 | 2120.00 | 7951.97 | 10278.67 |
| (b2) G_q 30-frame [blobs CACHED] | 40.55 | 19.19 | 38.74 | 72.81 |
| (c) Random-walk descriptors (G_q) | 99.46 | 63.89 | 94.38 | 218.82 |
| (d) Descriptor matching (DbIndex) | 250.98 | 150.69 | 250.49 | 503.29 |
| (e) Stage A back-end (RANSAC+GN) | 320.01 | 104.56 | 365.32 | 433.24 |
| Total [incremental 1f blob + (b2) cached G_q] | 980.56 | 345.94 | 1046.45 | 1506.54 |
| Total [full 30f recomputed (b1) G_q] | 8117.07 | 2284.30 | 8787.39 | 10939.92 |
