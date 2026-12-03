# Phase 2A Controlled Accuracy Audit (`baseline-v1`, `SYNTHIA-SEQS-04-SUMMER`)

Controlled 5-seed (`seeds 0..4`, `stride=1`, `N=872` windows/seed, `kept_ids=[2..9]`) and stride-2 (`N=436` windows) audit executed on branch `audit/phase2a` with zero modifications to `src/xview/` pipeline logic or `configs/default.yaml`. All multi-window uncertainties use 30-frame circular block-bootstrap 95% CIs (`1,000` resamples, `np.random.default_rng(2026)`).

---

## Q1. Why is unfiltered accuracy about 17% instead of 85%?

**Answer (two sentences):** Unfiltered accuracy on `baseline-v1` is `22.71% ± 1.44%` across all queries (`17.45%` on the pre-fix `kept_ids=[2..8,15]` baseline) primarily because `98.39%` of top-5 descriptor matches are geometric outliers (`> 5 m` from ground truth) and `39.01%` of queries receive fewer than 3 GT-consistent matches (`14.72%` receive zero), causing 3-point RANSAC to lock onto aliased street-motif false alignments. Meanwhile, the paper's `85%` is a **filtered precision at a high-confidence operating point**, and when we similarly filter our Stage A predictions via `n_inliers >= tau`, precision reaches `87.21% ± 4.10%` at `R=0.20` (`6.4%` queries accepted) and `95.49% ± 6.04%` at `R=0.10` (`2.9%` queries accepted).

### Supporting Evidence (`reports/audit/q1/`)

1. **Q1a — Operating-Point Table (`n_inliers >= tau` vs. `s <= t_c`, both recall definitions)** ([q1a_operating_points.csv](q1/q1a_operating_points.csv)):
   - Ground-truth baseline (`Recall = TP / P_total` at `100%` recall): `P_total / N = 22.71%` unfiltered `Acc@20m` (`baseline-v1` with `kept_ids=[2..9]` and GN `t = T_init[:3, 3]`, vs. `17.45%` on pre-fix `full_seed_*.csv`). Under `Recall_all = TP / N_all`, recall cannot exceed unfiltered accuracy (`22.71%`), so `target_recall >= 0.30` has `0/5` valid seeds.
   - Selected `n_inliers >= tau` operating points (`Recall = TP / P_total`, 5-seed mean ± std, 95% block-bootstrap CI):
     - `R=0.10` (`tau=15.0`): Precision **`95.49% ± 6.04%`** (CI `[87.9%, 100.0%]`), Accepted **`2.87%`** of all queries (`R_correct=11.93%`, `R_all=2.71%`)
     - `R=0.20` (`tau=12.2`): Precision **`87.21% ± 4.10%`** (CI `[75.3%, 91.6%]`), Accepted **`6.44%`** of all queries (`R_correct=24.45%`, `R_all=5.57%`)
     - `R=0.30` (`tau=11.0`): Precision **`80.19% ± 5.87%`** (CI `[65.8%, 86.5%]`), Accepted **`9.66%`** of all queries (`R_correct=33.75%`, `R_all=7.68%`)
     - `R=0.50` (`tau=8.4`): Precision **`57.49% ± 2.94%`** (CI `[40.9%, 69.4%]`), Accepted **`22.80%`** of all queries (`R_correct=57.21%`, `R_all=13.03%`)
     - `R=1.00` (`tau=3.2`): Precision **`23.02% ± 1.47%`** (CI `[14.9%, 31.6%]`), Accepted **`98.69%`** (`R_all=22.71%`)
   - Under `s <= t_c`, precision stays near random baseline across the sweep: **`13.86%`** (`R=0.10`), **`16.71%`** (`R=0.20`), **`18.41%`** (`R=0.30`), **`22.88%`** (`R=1.00`).

2. **Q1b — Query Graph Size vs. Accuracy** ([q1b_graph_size_bins.csv](q1/q1b_graph_size_bins.csv), [q1b_graph_size_vs_acc.png](q1/q1b_graph_size_vs_acc.png)):
   - `<20` (`n=63`, `7.2%`): `Acc@20m = 3.17% ± 2.24%` (CI `[0.0%, 10.0%]`), median err `143.79 m`
   - `20-40 (Paper range)` (`n=162`, `18.6%`): `Acc@20m = 13.21% ± 2.83%` (CI `[3.5%, 25.4%]`), median err `61.31 m`
   - `41-60` (`n=230`, `26.4%`): `Acc@20m = 26.78% ± 1.84%` (CI `[16.4%, 36.9%]`), median err `62.58 m`
   - `61-80` (`n=238`, `27.3%`): **`Acc@20m = 37.56% ± 1.32%`** (CI `[20.3%, 55.5%]`), median err `42.57 m`
   - `81-100` (`n=60`, `6.9%`): `Acc@20m = 13.33% ± 4.35%` (CI `[6.6%, 26.2%]`), median err `80.61 m`
   - `>100` (`n=119`, `13.6%`): `Acc@20m = 13.11% ± 4.07%` (CI `[6.9%, 20.6%]`), median err `51.07 m`
   - Only `18.6%` of query graphs match the paper's `20–40` size; `74.2%` are larger (`41–182` vertices), and accuracy peaks at `61–80` vertices (`37.56%`) while collapsing at `<20` (`3.17%`) and degrading above `80` (`~13.2%`).

3. **Q1c — 3D Vertex Position Offset Distribution** ([q1c_vertex_position_error.csv](q1/q1c_vertex_position_error.csv), [q1c_vertex_offset_hist.png](q1/q1c_vertex_offset_hist.png)):
   - `Nearest same-class G_db vertex` (55,394 `G_q` vertices): median **`6.70 m`**, p90 **`18.72 m`**, `91.03% <= 20 m` (`2 × merge_dist`), `32.65% <= 5.0 m` (`inlier_thresh_m`). Matches the paper's `<= 2 × merge_dist` structural offset bound, but shows `67.35%` of *even the true nearest landmarks* sit farther than RANSAC's `5.0 m` threshold.
   - `All top-5 descriptor matches` (`265,139` pairs/seed): median **`100.83 ± 0.67 m`**, p90 **`204.46 ± 0.85 m`**, `89.99% > 20 m`, only **`1.46% <= 5.0 m`**.
   - `Corridor matches (<= 20 m)`: median `12.30 ± 0.09 m`, p90 `18.28 ± 0.04 m`, `14.61% <= 5.0 m`.

4. **Q1d — Descriptor Aliasing** ([q1d_aliasing.csv](q1/q1d_aliasing.csv), [q1d_aliasing_hist.png](q1/q1d_aliasing_hist.png)):
   - Fraction of top-5 matches within `5 m` of GT: **`1.61% ± 0.03%`** (CI `[1.21%, 2.04%]`; `mean = 4.45` true pairs out of `304.1` matches/query). Within `20 m`: **`10.34% ± 0.15%`** (CI `[8.30%, 12.76%]`).
   - Queries with **zero** GT-consistent matches (`<= 5 m`): **`14.72% ± 1.61%`** (CI `[7.52%, 23.01%]`); within `10 m`: `8.07%`; within `20 m`: `2.66%`.
   - Queries with **`< 3` GT-consistent matches (`<= 5 m`)**: **`39.01% ± 1.17%`** (CI `[28.00%, 51.33%]`) — algebraically impossible for 3-point RANSAC to form a valid true consensus without raising `inlier_thresh_m` or reducing descriptor aliasing.

5. **Q1e — Ground-Truth Alignment Sanity Check** ([q1e_gt_alignment.csv](q1/q1e_gt_alignment.csv)):
   - Across 10 sampled `Omni_B` windows, static pixels projected via `poses_b[j] @ P4` sit **`0.427 m`** median (`2.764 m` p90) from `Omni_F`'s world cloud, with `max ||pos_F - pos_B|| = 0.0001 m`, ruling out coordinate or pose convention bugs.

`confidence: high`

---

## Q2. Do my PR curves match the paper's, and where do they differ?

**Answer (two sentences):** Under our reading of the paper's score (`s <= t_c` RMS residual), our PR curve does **not** match the paper: it stays flat near `~23%` precision (`PR AUC = 0.195 ± 0.017`, failing to climb at low recall), whereas ranking by `n_inliers >= tau` produces a paper-like monotonically decreasing PR curve (`P@R=0.20 = 87.2%`, `PR AUC = 0.635 ± 0.023` under `Recall = TP / (TP + FN)`) — though under `Recall = TP / N_all` our curve drops sharply to `28.2%` at `R=0.20` because unfiltered recall is capped at `22.71%`. Across ablations (`6a, 6b, 6c, 6e`), we reproduce **6a** (`n=200, m=3` best) and **6b** (`L=30 > L=15`), disagree on **6c** (`5 m` beats the paper's stated `10 m` optimum), and obtain a strong gap (`static 24.1%` vs `dynamic 0.23%`) on **6e** where the paper reported inconclusive results.

### Supporting Evidence (`reports/audit/q2/`)

1. **Q2a — PR Curves & Paper Comparison Table** ([q2a_pr_curves.png](q2/q2a_pr_curves.png), [q2a_pr_curves.csv](q2/q2a_pr_curves.csv), [q2a_paper_comparison.csv](q2/q2a_paper_comparison.csv)):

| Metric / Curve | Ours (`5-seed mean ± std`) | Paper (`arXiv:1709.09905v3`) |
|---|---:|---|
| `s <= t_c (RMS_inliers)` \| `Recall = TP / (TP + FN)` | `PR AUC = 0.195 ± 0.017`, `P@R0.2–0.5 = 23.4% ± 1.3%` | `paper value: not provided` *(Sec. IV-C gives no numeric `s` formula or grid; Fig. 7c operating point = `85%` within `20 m`)* |
| `s <= t_c (RMS_inliers)` \| `Recall = TP / N_all` | `PR AUC = 0.045 ± 0.007`, `P@R0.2 = 23.3% ± 1.5%`, `R>0.23: n/a` | `paper value: not provided` |
| `n_inliers >= tau` \| `Recall = TP / (TP + FN)` | `PR AUC = 0.635 ± 0.023`, `P@R0.2 = 87.2% ± 4.1%`, `P@R0.3 = 80.2% ± 5.9%` | `paper value: not provided` *(qualitative PR envelope rises toward 1.0 at low recall like Fig. 6/7a)* |
| `n_inliers >= tau` \| `Recall = TP / N_all` | `PR AUC = 0.144 ± 0.009`, `P@R0.2 = 28.2% ± 4.9%`, `R>0.23: n/a` | `paper value: not provided` *(in Paper Fig. 7a, SYNTHIA curve remains >0.8 past R=0.6)* |

2. **Q2b — Re-run Ablations (`stride=2`, `N=436` windows, `kept_ids=[2..9]`)** ([q2b_ablation_summary.csv](q2/q2b_ablation_summary.csv), [q2b_ablations.png](q2/q2b_ablations.png)):

| Ablation | Measured Results (`Acc@20m` [95% CI] \| `s` PR AUC \| `n_inliers` PR AUC) | Paper Statement | Reproduced? |
|---|---|---|---|
| **6a** (`n, m`) | **`(200,3): 27.5%`** `[17.4, 38.3]` (`s: 0.255`, `inl: 0.673`) > `(200,4): 21.8%` > `(500,5): 18.6%` > `(200,5): 16.5%` > `(500,3): 12.2%` | `n=200 and m in 3-5 best` | **Yes** (`(200, 3)` best across all metrics) |
| **6b** (`L`) | `L=30: 21.8%` `[14.7, 30.7]` (`s: 0.174`, `inl: 0.580`) > `L=15: 15.5%` `[9.9, 21.6]` (`s: 0.141`, `inl: 0.489`) | `larger query graph is better` | **Yes** (`L=30 > L=15`) |
| **6c** (`merge`) | **`5 m: 25.5%`** `[15.4, 35.1]` (`V_db=2545`, `s: 0.267`, `inl: 0.639`) > `10 m: 21.8%` (`V_db=1210`) > `20 m: 6.2%` (`V_db=485`) | `10 m best` | **No** (`5 m` outperforms `10 m` on accuracy & both PR AUCs, though 95% CIs overlap) |
| **6e** (`classes`) | `static: 24.1%` `[16.0, 33.0]` (`s: 0.205`, `inl: 0.606`) ≈ `all: 21.8%` `[14.2, 30.3]` >> `dynamic (Car): 0.23%` `[0.0, 0.7]` (`V_db=142`) | `inconclusive` | **Partial/Different** (`static` ≈ `all`, but `dynamic` alone collapses to `0.23%`) |

`confidence: medium` *(exact numeric coordinates of paper PR curves and exact `t_c`/`s` definition are absent from `ethz-asl/x-view` and `arXiv:1709.09905v3`, limiting numeric point-by-point matching).*

---

## Q3. Why does `n_inliers` ranking give high precision while my RMS-residual ranking (`s`) does not?

**Answer (two sentences):** Unweighted RMS residual `s` fails (`AUROC = 0.451 ± 0.008`, `PR AUC = 0.195 ± 0.017`) because **`50.69%` of wrong localizations occur with only `3–5` consensus inliers**, where 6-DoF alignment overfits sparse aliased triplets to artificially low residuals (`median s = 1.96 m` at `n_inliers=3`, vs. `3.01–3.08 m` at `n_inliers >= 9`). By contrast, `n_inliers` directly measures geometric consensus size (`AUROC = 0.799 ± 0.016`, `PR AUC = 0.635 ± 0.023`), generalizing cleanly on the completely disjoint held-out trajectory segment (`j = 480..900`, `PR AUC = 0.671` vs. `0.181` for RMS-only and `0.385` for Dev-tuned `RMS with k_min=8`).

### Supporting Evidence (`reports/audit/q3/`)

1. **Q3a — Per-Query Logs**: Saved for all 5 seeds (`872` rows/seed) in `reports/audit/q3/per_query_seed_{0..4}.csv` with `n_inliers`, `s` (`rms_inliers_gn`), `rms_all_matches`, `mean_inlier_dist`, `inlier_ratio`, and `error_m`.

2. **Q3b — Score Distributions, AUROC & PR-AUC** ([q3b_score_auroc_prauc.csv](q3/q3b_score_auroc_prauc.csv), [q3b_score_distributions.png](q3/q3b_score_distributions.png)):

| Confidence Score | AUROC (Mean ± Std, [95% CI]) | PR AUC (`over_correct`, Mean ± Std, [95% CI]) | `P@R=0.20` | `P@R=0.30` |
|---|---|---|---|---|
| **`n_inliers`** | **`0.799 ± 0.016`** `[0.723, 0.855]` | **`0.635 ± 0.023`** `[0.422, 0.760]` | **`87.21%`** | **`80.19%`** |
| `inlier_ratio` | `0.654 ± 0.013` `[0.546, 0.749]` | `0.295 ± 0.014` `[0.163, 0.487]` | `35.13%` | `35.07%` |
| `-rms_all_matches` | `0.508 ± 0.005` `[0.408, 0.621]` | `0.225 ± 0.016` `[0.146, 0.314]` | `25.00%` | `25.00%` |
| `-mean_inlier_dist` | `0.457 ± 0.008` `[0.426, 0.493]` | `0.198 ± 0.018` `[0.133, 0.283]` | `23.50%` | `23.50%` |
| `-s` (`-rms_inliers`) | `0.451 ± 0.008` `[0.417, 0.488]` | `0.195 ± 0.017` `[0.133, 0.270]` | `23.44%` | `23.44%` |

3. **Q3c — Wrong Localizations Binned by `n_inliers` & RMS vs. Count** ([q3c_wrong_by_inliers.csv](q3/q3c_wrong_by_inliers.csv), [q3c_rms_vs_inliers.png](q3/q3c_rms_vs_inliers.png)):
   - `n_inliers = 3`: `7.17%` of wrong queries, **`s_median = 1.96 m`** (`s_p10 = 1.06 m`), `mean error = 113.0 m`
   - `n_inliers = 4`: **`19.93%`** of wrong queries, `s_median = 2.52 m` (`s_p10 = 1.72 m`), `mean error = 114.4 m`
   - `n_inliers = 5`: **`23.59%`** of wrong queries, `s_median = 2.74 m`, `mean error = 105.4 m`
   - `n_inliers = 6`: `19.38%` of wrong queries, `s_median = 2.87 m`, `mean error = 94.1 m`
   - `n_inliers >= 10`: only `4.93%` (`4.18%` in `10–12`, `0.75%` in `>=13`), `s_median = 3.05–3.08 m`.
   - True positive inliers carry real geometric centroid noise (~`6.7 m` nearest-vertex offset), so genuine consensus fits exhibit larger `s` (`~2.5–3.5 m`) than 3-point overfitting aliases (`~1.0–2.0 m`), making `-s` anti-correlated with correctness (`AUROC = 0.451 < 0.50`).

4. **Q3d — Disjoint Held-Out Trajectory Segment Evaluation** ([q3d_heldout_variants.csv](q3/q3d_heldout_variants.csv), [q3d_heldout_pr.png](q3/q3d_heldout_pr.png)):
   - Split: `Dev` (`j = 29..449`, 421 windows), `Buffer` (`j = 450..479`, excluded so zero frames overlap), **`Held-Out`** (`j = 480..900`, 421 unseen windows). `k_min = 8` for `rms_with_min_inliers` was selected strictly on `Dev`.
   - **`Held-Out` (`j = 480..900`) results (5-seed mean ± std)**:
     - **`inlier_count (n_inliers)`**: **`AUROC = 0.828 ± 0.017`**, **`PR AUC = 0.671 ± 0.043`** (CI `[0.269, 0.849]`), `P@R0.20 = 93.26%`, `P@R0.30 = 88.10%`
     - `rms_with_min_inliers (-s, k_min=8)`: `AUROC = 0.752 ± 0.023`, `PR AUC = 0.385 ± 0.071` (CI `[0.135, 0.608]`), `max_recall = 63.5%`, `P@R0.20 = 63.93%`
     - `inlier_ratio`: `AUROC = 0.643 ± 0.026`, `PR AUC = 0.257 ± 0.014`
     - `rms_all_matches (-rms_all)`: `AUROC = 0.549 ± 0.025`, `PR AUC = 0.222 ± 0.014`
     - `mean_inlier_dist (-mean)`: `AUROC = 0.453 ± 0.018`, `PR AUC = 0.184 ± 0.016`
     - `rms_inliers_only (-s, k_min=3)`: `AUROC = 0.448 ± 0.018`, `PR AUC = 0.181 ± 0.015` (CI `[0.087, 0.304]`)

`confidence: high`

---

## Open Questions

1. **What exact consensus metric `s` did the paper optimize for PR thresholding?** Our evidence (`paper_spec.md`, Q3b–d) confirms `ethz-asl/x-view` has no code and the paper leaves `s` undefined algebraically; using unweighted inlier RMS actively anti-predicts correctness (`AUROC = 0.451`), whereas `n_inliers` or `Stage B` normalized residuals succeed. Should `n_inliers` (or `-n_inliers` / combined score) replace `s` as the primary PR threshold in downstream Phase 2B improvements?
2. **Why does `merge_dist_m = 5 m` beat `10 m` and why do 74.2% of `G_q` windows exceed `40` vertices?** Is the paper achieving `20–40` vertices and `10 m` best performance via a shorter depth cap (`max_depth_m < 100 m`, e.g., `30–50 m`), a larger `min_blob_px`, or instance-level merging rather than connected-component class blobs?
3. **Can outlier rejection before RANSAC improve unfiltered recall above `22.71%`?** Since `39.01%` of queries currently receive `< 3` GT-consistent matches in `top_k = 5` (`5 m`), should we investigate descriptor stop-lists / degree filtering (dropping low-degree aliased walks) or widening `inlier_thresh_m` relative to the measured `6.70 m` nearest-vertex centroid shift?
4. **Can Stage B pose-graph residuals (`stage_b` residual or weighted inlier-count + odometry consistency) be vectorized / sped up** so 5-seed full evaluation of Stage B is tractable alongside Stage A?
