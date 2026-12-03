# Task D2: Back-to-Back Repeatability Check (Unmodified `bench_timing.py`)

- **Result**: **FAIL** on raw back-to-back repeatability (`+60.48%` drift on `total_cached_incremental_ms`, threshold `< 5%`; `+38.6%..+73.8%` across individual stages, threshold `< 10%`).
- **Hardware / Power Environment**: `Intel(R) Core(TM) Ultra 7 155H`, `Acer (e9d06e15-8e06-4ac5-a911-2da18897f49b)`, **`Discharging (BatteryStatus=1, 44% remaining)`**.

| Stage | Run 1 Mean (ms) | Run 2 Mean (ms) | Delta (`R2 vs R1`) | Symmetric Diff | Limit | Pass? |
|---|---:|---:|---:|---:|---:|:---:|
| `blob_single_frame_ms` | 194.98 | 281.53 | +44.4% | 36.3% | <10% | `False` |
| `gq_recomputed_30f_ms` | 5820.17 | 8203.05 | +40.9% | 34.0% | <10% | `False` |
| `gq_cached_30f_ms` | 33.42 | 46.31 | +38.6% | 32.4% | <10% | `False` |
| `desc_gen_ms` | 68.33 | 104.59 | +53.1% | 41.9% | <10% | `False` |
| `match_ms` | 156.95 | 272.76 | +73.8% | 53.9% | <10% | `False` |
| `backend_stage_a_ms` | 206.81 | 354.72 | +71.5% | 52.7% | <10% | `False` |
| `total_cached_incremental_ms` | 660.48 | 1059.92 | +60.5% | 46.4% | <5% | `False` |
| `total_recomputed_window_ms` | 6252.25 | 8935.12 | +42.9% | 35.3% | <5% | `False` |

## Root-Cause Diagnostic (`per_query` Intra-Run Drift)

- **Run 1**: first 5 timed windows average **`447.2 ms`**, rising steadily to **`1303.8 ms`** on the last 5 windows (`2.9x` slowdown during a single run).
- **Run 2** (immediately following Run 1): starts already throttled at **`1014.9 ms`** and ends at **`1232.3 ms`**.
- **Cause**: On battery power under the `Acer` balanced plan, the hybrid `Intel Ultra 7 155H` exits short PL2 turbo (Run 1 queries 1–5) and either thermally throttles or migrates single-thread work to efficiency cores during the heavy ~3 min `(b1) 30f recomputed` loop. Note that Run 1's last 5 windows (`1303.8 ms`) and Run 2's last 5 windows (`1232.3 ms`) are within `~5.6%` once thermally/power settled, while Phase 1's `timing_baseline.md` (`980.56 ms`) fell directly in this mid-throttle band.
- **Mitigation in D3/D4**: Pin single-thread affinity to P-core (`mask = 0x1`) if possible, separate heavy `(b1)` recomputed loops from cached fast-stage sweeps (with steady-state warm-up), and verify two consecutive cached runs stabilize within `< 5%`.
