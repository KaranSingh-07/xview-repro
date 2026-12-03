# Deviations

Intentional departures from the X-View paper or the InterDigital reference
implementation. Each deviation is numbered and justified.

| ID | What | Paper / reference does | We do | Why |
|----|------|----------------------|-------|-----|
| D1 | Random state | InterDigital uses `np.random` global state | We pass `np.random.default_rng(seed)` explicitly everywhere | Reproducibility; avoids hidden coupling |
| D2 | Pose convention fix | Paper does not discuss | We apply a signed permutation P discovered empirically and record it in `configs/conventions.yaml` | SYNTHIA rotation blocks have det ≈ −1; without P, back-projected clouds are mirrored |
| D3 | Manual tie-break for `conventions.yaml` | `discover_conventions.py` requires ≥ 3× margin over runner-up in both metrics | Selected `-x-y-z_z` ($P = -\mathbf{I}_3$, `depth_mode: "z"`) manually over `-x-y-z_range` | Both top candidates share $P = -\mathbf{I}_3$; `-x-y-z_z` has 1.79× lower temporal error (0.64% vs 1.15%) and yields orthogonal straight walls in `reports/convention_topdown_winner.png` (whereas `range` bows walls inward), while 0.5 m voxel quantization made their cross-camera scores similar (0.3234 m vs 0.2955 m) |
| D4 | Gauss-Newton initial translation | Audit found `t = np.mean(P_db, axis=0)` discarded `-R @ mean(P_q)` when `mean(P_q) != 0` | Initialize `t = T_init[:3, 3].copy()` (the Umeyama RANSAC refit translation `mu_d - R @ mu_s`) | Ensures iteration 0 starts directly at the RANSAC consensus minimum rather than spiking initial residual cost |
