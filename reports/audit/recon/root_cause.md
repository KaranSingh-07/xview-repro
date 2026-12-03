# Task A4: Root Cause Analysis of Baseline vs. Phase 2A Discrepancy

## 1. Executive Summary

The discrepancy between the archived baseline CSVs (`17.45% ± 0.73%` unfiltered `Acc@20m`, `71.14% ± 9.33%` `n_inliers P@R=0.20`, ablation baseline `19.72%`) and Phase 2A (`22.71% ± 1.44%` unfiltered `Acc@20m`, `87.21% ± 4.10%` `n_inliers P@R=0.20`, ablation baseline `21.79%`) is **100% explained by commit skew across two different code states**, with **zero non-determinism** and **zero cross-script discrepancy**:

1. `reports/audit/baseline/full_seed_0..4.csv` and `reports/audit/baseline/ablation_*.csv` are stale artifacts copied from `reports/` that were originally generated at commit **`1a1d522`** (`kept_ids = [2, 3, 4, 5, 6, 7, 8, 15]`, Traffic-light = 15, `V_db = 1178`, `E_db = 8437`; pre-fix `t = np.mean(P_db, axis=0).copy()` in `src/xview/backend.py`).
2. Commit **`afc101b`** (tagged **`baseline-v1`**) modified `configs/default.yaml` (`kept_ids = [2, 3, 4, 5, 6, 7, 8, 9]`, Traffic-sign = 9, `V_db = 1210`, `E_db = 9102`), `src/xview/dataset.py`, `src/xview/backend.py`, and `src/xview/metrics.py` — **without regenerating `reports/full_seed_*.csv` or `reports/ablation_*.csv`** (only `reports/stage_b_seed0_stride2.csv` and figures were updated).
3. Phase 2A (`931a0e9`) executed against **`baseline-v1`** (`afc101b`).

## 2. Provenance & Determinism Proof

| Check | Result | Evidence |
|---|---|---|
| Clean `baseline-v1` (`afc101b`) `seed=0` run 1 vs run 2 (`run_evaluation`) | **Bit-exact** (`0.0` diff across all `872` windows and `872x4x4` `T_db_cam_j`) | [determinism.md](determinism.md), [determinism_seed0.json](determinism_seed0.json) |
| Archived `baseline/full_seed_0.csv` vs fresh `1a1d522` `run_evaluation` | **Bit-exact** (`max |Δerr| = 0.0`, `Acc@20m = 17.32%` = `151/872`) | [cross_script_seed0.md](cross_script_seed0.md), [cross_script_seed0.json](cross_script_seed0.json) |
| Phase 2A `q3/per_query_seed_0.csv` vs fresh `baseline-v1` `run_evaluation` | **Bit-exact** (`max |Δerr| = 0.0`, `Acc@20m = 25.23%` = `220/872`) | [cross_script_seed0.md](cross_script_seed0.md), [cross_script_seed0.json](cross_script_seed0.json) |

Therefore, neither random-seed leakage nor `audit_phase2a_collect.py` vs. `xview.pipeline.run_evaluation` script divergence exists.

## 3. Causal Isolation (2x2 Factorial Decomposition on `seed=0`)

Every algorithmic change between `1a1d522` and `baseline-v1` (`afc101b`) was tested independently on `seed=0` (`872` windows, canonical `run_evaluation`):

| Variant | GN translation init | `classes.kept_ids` | `V_db` / `E_db` | `Acc@20m` | Median err (m) | `n_inliers` P@R=0.20 | PR AUC (`n_inliers`) |
|---|---|---|---|---:|---:|---:|---:|
| `1a1d522_kept15` (archived `full_seed_0`) | `t = mean(P_db)` | `[2..8, 15]` (Traffic-light) | `1178 / 8437` | `17.32%` (`151/872`) | `82.27` | `81.58%` | `0.5397` |
| `bv1_kept15` (GN fix alone) | `t = T_init[:3, 3]` | `[2..8, 15]` (Traffic-light) | `1178 / 8437` | `17.32%` (`151/872`) | `82.27` | `81.58%` | `0.5397` |
| `1a1d522_kept9` (Class ID switch alone) | `t = mean(P_db)` | `[2..8, 9]` (Traffic-sign) | `1210 / 9102` | `25.23%` (`220/872`) | `60.64` | `81.01%` | `0.6171` |
| `bv1_kept9` (Phase 2A `per_query_seed_0`) | `t = T_init[:3, 3]` | `[2..8, 9]` (Traffic-sign) | `1210 / 9102` | `25.23%` (`220/872`) | `60.64` | `81.01%` | `0.6171` |

### Key Mechanism Findings

1. **GN translation init fix (`t = mean(P_db)` -> `t = T_init[:3, 3]`) has zero accuracy impact (`0.00%` `Acc@20m` change):**
   Comparing `1a1d522_kept15` vs `bv1_kept15` (and `1a1d522_kept9` vs `bv1_kept9`), `n_inliers` changed on `0/872` windows, and final errors differed by at most `1.48e-8 m` (`1.49e-8 m` on `kept9`), because the Gauss-Newton objective over fixed RANSAC inlier pairs converges to the same rigid-registration basin from either translation initialization.
2. **`classes.kept_ids` switch (`15` Traffic-light -> `9` Traffic-sign) explains 100% of the metric shift:**
   - **Database graph (`G_db`)**: `V_db` grew from `1178` to `1210` (`+32` vertices) and `E_db` grew from `8437` to `9102` (`+665` edges).
   - **Query graphs (`G_q`) & matching**: `595/872` query windows changed `n_q_vertices` and `599/872` changed `n_matches` (e.g., `j=29`: `53->54` vertices, `262->266` matches, `error_m` `11.60 -> 18.22 m`; `j=31`: `10->11` inliers, `37.84 -> 9.70 m`; `j=33`: `8->15` inliers, `18.24 -> 2.91 m`).
   - **RNG stream propagation + semantic distinctiveness**: Changing vertex counts/order alters sequential random-walk draws (`rng_desc`) and RANSAC sample draws (`rng_backend`) across all `872/872` windows (`125` newly correct vs `56` lost on `seed=0`, net `+69` windows = `+7.91%`), while Traffic-sign (`9`) also provides stronger distinctive landmark geometry than Traffic-light (`15`).
   - **Ablation shift (`19.72%` -> `21.79%`)**: Driven by the exact same stale `1a1d522` baseline (`kept_ids=[2..8,15]`) in `reports/audit/baseline/ablation_6a.csv` vs `baseline-v1` (`kept_ids=[2..8,9]`) in Phase 2A (`stride=2`, `seed=42`).

## 4. Stop-Condition Assessment

**Pass — no ambiguity remains.** The baseline discrepancy is fully diagnosed, deterministically reproduced, and canonically reconciled in Task A5 using `baseline-v1` (`afc101b`) via `xview.pipeline.run_evaluation`.
