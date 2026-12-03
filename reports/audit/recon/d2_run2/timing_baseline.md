# Baseline Single-Thread Timing (`reports/audit/timing_baseline.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`reports/audit/bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 281.53 | 73.40 | 266.66 | 377.58 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | 8203.05 | 1688.34 | 8408.42 | 10517.10 |
| (b2) G_q 30-frame [blobs CACHED] | 46.31 | 19.56 | 46.96 | 73.33 |
| (c) Random-walk descriptors (G_q) | 104.59 | 60.64 | 106.86 | 210.21 |
| (d) Descriptor matching (DbIndex) | 272.76 | 160.22 | 266.49 | 541.67 |
| (e) Stage A back-end (RANSAC+GN) | 354.72 | 84.63 | 385.55 | 429.99 |
| Total [incremental 1f blob + (b2) cached G_q] | 1059.92 | 324.03 | 1122.88 | 1577.77 |
| Total [full 30f recomputed (b1) G_q] | 8935.12 | 1838.66 | 9255.18 | 10977.78 |
