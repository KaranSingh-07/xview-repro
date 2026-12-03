# Task A2: `baseline-v1` Determinism Check (`seed=0`)

- **Worktree tag**: `baseline-v1` (`afc101b`)
- **Canonical entry point**: `xview.pipeline.run_evaluation` with non-modifying `recording_solver` wrapper over `localize_query_stage_a`
- **Environment**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`
- **Overall bit-exact**: `True`

| Field | Bit-exact? | Max abs diff |
|---|---:|---:|
| `j` (872 windows) | `True` | `0` |
| `error_m` | `True` | `0.0` |
| `s` | `True` | `0.0` |
| `n_inliers` | `True` | `0` |
| `n_q_vertices` | `True` | `0` |
| `n_matches` | `True` | `0` |
| `T_db_cam_j` (872x4x4) | `True` | `0.0` |

## Summary Metrics (Run 1 == Run 2)

- `db_vertices`: `1210`, `db_edges`: `9102`
- `n_queries`: `872`, `accepted_fraction`: `0.998853`
- `Acc@20m` (`success_at_d[20]`): `0.252294`
- `median_error_m`: `60.642758`
- `n_inliers P@R=0.20`: `0.810127`
- `s P@R=0.20`: `0.256188`
