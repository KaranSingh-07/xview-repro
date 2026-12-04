# Single-Thread Timing (`timing_after.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H (`pin_cpu=0`, `--skip-recomputed`, cached Stage A path, power state not recorded)
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`../reference/bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 50.38 | 4.55 | 49.84 | 57.33 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | nan | nan | nan | nan |
| (b2) G_q 30-frame [blobs CACHED] | 17.76 | 5.83 | 17.91 | 25.71 |
| (c) Random-walk descriptors (G_q) | 11.61 | 5.72 | 11.42 | 22.23 |
| (d) Descriptor matching (DbIndex) | 6.58 | 3.23 | 7.02 | 11.52 |
| (e) Stage A back-end (RANSAC+GN) | 11.92 | 5.56 | 10.64 | 23.65 |
| Total [Stage A, incremental 1f blob + (b2) cached G_q] | 98.25 | 19.74 | 94.64 | 133.07 |
| Total [Stage A, full 30f recomputed (b1) G_q] | nan | nan | nan | nan |
