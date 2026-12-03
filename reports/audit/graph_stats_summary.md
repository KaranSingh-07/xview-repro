# Graph Statistics Audit (`G_db` and All 872 Query Windows `G_q`)

- **Config**: `kept_ids=[2, 3, 4, 5, 6, 7, 8, 9]`, `merge_dist_m=10.0`, `edge_radius_m=20.0`, `window=30`, `stride=1`
- **`G_db`**: `1210` vertices, `9102` edges, mean degree `15.04` (median `15.0`, p95 `31.5`, max `44`, isolated `31`, deg-1 `41`)
- **`G_q` vertex count (`N=872`)**: mean `63.53 ± 35.43`, median `59.0`, IQR `[39.0, 76.0]`, range `[9, 182]`, p95 `138.0`
- **Comparison with Paper's 20–40 vertices**: `18.6%` of windows fall inside `[20, 40]`, `7.2%` are `< 20`, and **`74.2%` exceed `40` vertices** (due to keeping `max_depth` up to 100 m and `merge_dist_m=10 m` producing larger ~33–73 vertex submaps).
- **`G_q` edge count**: mean `378.9 ± 222.8`, median `361.0`, range `[28, 1021]`
- **`G_q` pooled vertex degree**: mean `11.93 ± 7.91`, median `12.0`, p95 `26.0`, max `41`, isolated `4.09%`, deg-1 `5.50%`

## Per-Class Breakdown
| Class ID | Name | `G_db` Vertices (%) | Mean `G_q` Vertices/Window |
|---:|---|---:|---:|
| 2 | Building | 345 (28.5%) | 19.71 |
| 3 | Road | 122 (10.1%) | 6.28 |
| 4 | Sidewalk | 167 (13.8%) | 9.74 |
| 5 | Fence | 15 (1.2%) | 2.66 |
| 6 | Vegetation | 204 (16.9%) | 9.08 |
| 7 | Pole | 171 (14.1%) | 9.04 |
| 8 | Car | 142 (11.7%) | 5.42 |
| 9 | Traffic sign | 44 (3.6%) | 1.59 |
