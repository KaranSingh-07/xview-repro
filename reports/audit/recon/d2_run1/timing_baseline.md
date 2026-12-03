# Baseline Single-Thread Timing (`reports/audit/timing_baseline.json`)
- **CPU**: Intel(R) Core(TM) Ultra 7 155H
- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- **Windows**: 3 warm-up + 30 timed (`reports/audit/bench_windows.json`); `G_db` V=1210, E=9102

| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| (a) Blob extraction (1 frame) | 194.98 | 64.61 | 181.07 | 314.63 |
| (b1) G_q 30-frame [blobs RECOMPUTED] | 5820.17 | 1722.44 | 5159.22 | 9345.72 |
| (b2) G_q 30-frame [blobs CACHED] | 33.42 | 15.75 | 30.22 | 61.23 |
| (c) Random-walk descriptors (G_q) | 68.33 | 44.67 | 54.46 | 149.06 |
| (d) Descriptor matching (DbIndex) | 156.95 | 124.75 | 116.56 | 407.65 |
| (e) Stage A back-end (RANSAC+GN) | 206.81 | 126.65 | 142.79 | 439.50 |
| Total [incremental 1f blob + (b2) cached G_q] | 660.48 | 323.58 | 515.02 | 1286.91 |
| Total [full 30f recomputed (b1) G_q] | 6252.25 | 1934.53 | 5721.54 | 10308.27 |
