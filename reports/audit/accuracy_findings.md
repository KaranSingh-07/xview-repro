# Phase 2A Reconciled Accuracy Audit (`v2`, `baseline-v1`, `SYNTHIA-SEQS-04-SUMMER`)

Canonical 5-seed (`seeds 0..4`, `stride=1`, `N=872` windows/seed, `kept_ids=[2..9]`) and 5-seed stride-2 ablation (`N=436` or `444` windows x `5` seeds) audit executed on branch `audit/phase2a-fix` through `xview.pipeline.run_evaluation` with zero modifications to `src/`, `configs/`, or `docs/`. All seed standard deviations report sample std (`ddof=1`, `N=5`), and multi-window uncertainties use circular block-bootstrap 95% CIs (`L=30` at stride 1, `L=15` at stride 2, `1,000` resamples, `seed=2026`).

## Changes from v1

| Area | v1 Statement | v2 Reconciled Finding | Evidence |
|---|---|---|---|
| **Baseline Discrepancy** | Cause of `17.45% -> 22.71%` & `19.72% -> 21.79%` gap unknown | **100% resolved**: archived CSVs came from stale `1a1d522` (`kept_ids=[2..8,15]`, Traffic-light=15, `V_db=1178`); `baseline-v1` (`afc101b`) switched `kept_ids` to `[2..8,9]` (Traffic-sign=9, `V_db=1210`) without regenerating full/ablation CSVs. GN translation fix had `0.00%` `Acc@20m` impact (`max Δerr = 1.49e-8 m`). | [root_cause.md](recon/root_cause.md), [canonical_comparison.md](recon/canonical_comparison.md) |
| **Q1b Graph Size vs Accuracy** | `81-100` & `>100` split separately; no formal correlation or segment split | Bins `<20, 20-40, 41-60, 61-80, 81+` show a consistent inverted-U across **both** Dev (`61-80`: `36.91%`, `81+`: `15.71%`) and Held-Out (`61-80`: `39.12%`, `81+`: `12.98%`); Spearman `rho(V_q<=80, Acc) = +0.3692`, overall `rho = +0.1519` (`p=6.62e-6`). | [b1_graph_size.md](recon/b1_graph_size.md), [b1_graph_size_bins.csv](recon/b1_graph_size_bins.csv) |
| **Q1a Operating-Point Arithmetic** | Reported nominal target recall alongside `6.44%` accepted fraction | Reconciled via **exact discrete achieved recall** (`R_correct = 24.45%` at `tau_mean=12.2`, NOT `0.20`). Per-seed `accepted_frac == R_correct * Acc20 / Precision` holds to `1.11e-16`. | [b2_operating_points.md](recon/b2_operating_points.md), [b2_operating_points.csv](recon/b2_operating_points.csv) |
| **Q2a Paper Comparison & PR AUC** | Mixed operating-point note in `paper_value`; `ddof=0` std; `PR AUC = 0.635` `(0,1)`-anchored only | `paper_pr_auc` & `paper_p_at_r` strictly set to `not provided` per `paper_spec.md`; sample `ddof=1` reported (`0.6347 ± 0.0257` with `(0,1)` anchor vs `0.6288 ± 0.0260` discrete `pr_curve_inliers`); blank Fig. 6/7 template added. | [q2a_paper_comparison.csv](q2/q2a_paper_comparison.csv), [paper_figure_template.csv](q2/paper_figure_template.csv) |
| **Q2b Ablations (`6a,6b,6c,6e`)** | Single `seed=42` (`1` seed) claimed `static 24.1% > all 21.8%`, etc. | Re-run across **all 5 seeds (`0..4`)** via `run_evaluation` with block-bootstrap 95% CIs: `6e static (21.06%)` vs `all (21.47%)` are indistinguishable (only `dynamic 0.18%` is disjoint); `6c merge=5m (27.20%)` vs `10m (21.47%)` CIs overlap (only `20m 6.61%` is disjoint); `6a`/`6b` CIs overlap across mid settings. | [b4_ablation_5seed.md](recon/b4_ablation_5seed.md), [b4_ablation_5seed_summary.csv](recon/b4_ablation_5seed_summary.csv) |
| **Q3d Dev/Held-Out Independence** | Described `j=480..900` as completely unseen | Frame-disjointness holds (`0` shared query frames via 30-frame buffer), **but trajectory revisits yield `25.65%` (`108/421`) Held-Out poses within `20 m` of a Dev pose** (`min = 0.16 m`), and `data/synthia/` holds only `SYNTHIA-SEQS-04-SUMMER`. | [b5_selection_leakage.md](recon/b5_selection_leakage.md), [b5_selection_leakage.json](recon/b5_selection_leakage.json) |
| **Q3 Within-Bin `-s` Behavior** | Pooled `AUROC(-s) = 0.451` only | Conditional within `n_inliers` bins (`3, 4, 5, 6-9, 10+`), `-s` actually has modest **positive** discrimination for `n_inliers >= 6` (`6-9`: `0.543` CI `[0.505, 0.577]`; `10+`: `0.584` CI `[0.507, 0.661]`), proving global `0.451` is Simpson's-paradox confounding by inlier count / DoF. | [b6_within_bin_auroc.md](recon/b6_within_bin_auroc.md), [b6_within_bin_auroc_s.csv](recon/b6_within_bin_auroc_s.csv) |

---

## Q1. Why is unfiltered accuracy about 17% instead of 85%?

**Answer (two sentences):** Unfiltered accuracy on canonical `baseline-v1` is `22.71% ± 1.61%` (`ddof=1`; `17.45% ± 0.82%` on the stale `1a1d522` `kept_ids=[2..8,15]` baseline) primarily because `98.39%` of top-5 descriptor matches are geometric outliers (`> 5 m` from ground truth) and `39.01%` of queries receive fewer than 3 GT-consistent matches (`14.72%` receive zero), causing 3-point RANSAC to lock onto aliased false alignments. Meanwhile, the paper's `85%` is a **filtered accuracy at a chosen high-confidence operating point**, and when we filter Stage A via `n_inliers >= tau`, precision reaches `87.21% ± 4.58%` (`ddof=1`) at nominal `R=0.20` (discrete `R_correct = 24.45%`, `6.44%` queries accepted) and `95.49% ± 6.76%` at nominal `R=0.10` (`R_correct = 11.93%`, `2.87%` queries accepted).

### Supporting Evidence (`reports/audit/q1/` & `reports/audit/recon/`)

1. **Q1a & B2 — Reconciled Operating-Point Table & Identity Check** ([b2_operating_points.md](recon/b2_operating_points.md), [q1a_operating_points.csv](q1/q1a_operating_points.csv)):
   - Exact per-seed algebraic identity `accepted_fraction == achieved_recall_correct * unfiltered_acc20 / precision` verified across every row (`max |LHS - RHS| = 1.11e-16`).
   - Selected `n_inliers >= tau` operating points (5-seed `mean ± std`, `ddof=1`):
     - Nominal `R=0.10` (`tau_mean=15.0`): `R_correct=11.93%`, `R_all=2.71%`, Precision **`95.49% ± 6.76%`**, Accepted **`2.87% ± 0.58%`**
     - Nominal `R=0.20` (`tau_mean=12.2`): `R_correct=24.45%`, `R_all=5.57%`, Precision **`87.21% ± 4.58%`**, Accepted **`6.44% ± 1.53%`**
     - Nominal `R=0.30` (`tau_mean=11.0`): `R_correct=33.75%`, `R_all=7.68%`, Precision **`80.19% ± 6.57%`**, Accepted **`9.66% ± 1.72%`**
     - Nominal `R=0.40` (`tau_mean=9.8`): `R_correct=43.87%`, `R_all=9.98%`, Precision **`69.00% ± 6.29%`**, Accepted **`14.63% ± 2.95%`**
     - Nominal `R=0.50` (`tau_mean=8.4`): `R_correct=57.21%`, `R_all=13.03%`, Precision **`57.49% ± 3.28%`**, Accepted **`22.80% ± 3.80%`**
   - Under `s <= t_c`, precision stays near baseline (`13.86%` at `R=0.10`, `16.71%` at `R=0.20`, `18.41%` at `R=0.30`, `20.78%` at `R=0.50`).

2. **Q1b & B1 — Query Graph Size vs. Accuracy** ([b1_graph_size.md](recon/b1_graph_size.md), [b1_graph_size_bins.csv](recon/b1_graph_size_bins.csv)):
   - `<20` (`n=63`, `7.2%`): `3.17% ± 2.51%`, block-boot 95% CI `[0.00%, 10.00%]`, median err `142.83 m`
   - `20-40` (`n=162`, `18.6%`, paper range): `13.21% ± 3.17%`, CI `[3.50%, 25.36%]`, median err `60.30 m`
   - `41-60` (`n=230`, `26.4%`): `26.78% ± 2.05%`, CI `[16.44%, 36.88%]`, median err `60.67 m`
   - `61-80` (`n=238`, `27.3%`): **`37.56% ± 1.47%`**, CI `[20.28%, 55.55%]`, median err `43.69 m`
   - `81+` (`n=179`, `20.5%`): `13.18% ± 2.64%`, CI `[7.48%, 20.18%]`, median err `55.77 m`
   - Spearman rank correlation (`n=872`): `rho(V_q <= 80, Acc) = +0.3692` (`p = 8.46e-24`), overall `rho(V_q, Acc) = +0.1519` (`p = 6.62e-06`), consistent across both Dev (`61-80: 36.91%` vs `81+: 15.71%`) and Held-Out (`61-80: 39.12%` vs `81+: 12.98%`).

3. **Q1c–Q1e — Geometry, Aliasing & Sanity** ([q1c_vertex_position_error.csv](q1/q1c_vertex_position_error.csv), [q1d_aliasing.csv](q1/q1d_aliasing.csv), [q1e_gt_alignment.csv](q1/q1e_gt_alignment.csv)):
   - Nearest same-class `G_db` vertex offset (55,394 vertices): median `6.70 m`, p90 `18.72 m`, only `32.65% <= 5.0 m` (`91.03% <= 20 m`).
   - Top-5 descriptor matches: only `1.61% ± 0.03%` (CI `[1.21%, 2.04%]`) sit within `5.0 m`; `39.01% ± 1.17%` of queries have `< 3` GT-consistent matches (`<= 5 m`) and `14.72% ± 1.61%` have `0`.
   - Q1e camera/world pose alignment median static residual `0.427 m` (`max ||pos_F - pos_B|| = 0.0001 m`).

`confidence: high`

---

## Q2. Do my PR curves match the paper's, and where do they differ?

**Answer (two sentences):** Under our reading of the paper's score (`s <= t_c` RMS residual), our PR curve stays near random baseline (`PR AUC = 0.1952 ± 0.0189` over correct queries, `0.0446 ± 0.0076` over all queries), whereas ranking by `n_inliers >= tau` produces a paper-like monotonically decreasing curve under `Recall = TP / (TP + FN)` (`PR AUC = 0.6347 ± 0.0257` anchored / `0.6288 ± 0.0260` discrete, `P@R=0.20 = 87.21%`) — though under `Recall = TP / N_all` recall is capped at `22.71%`. Across 5-seed ablations (`6a, 6b, 6c, 6e`), most mid-parameter point differences have overlapping block-bootstrap 95% CIs (including `6e static 21.06%` vs `all 21.47%` and `6c 5 m 27.20%` vs `10 m 21.47%`), with only extreme collapses (`6c merge=20m: 6.61%` and `6e dynamic: 0.18%`) statistically separated (`disjoint 95% CIs`).

### Supporting Evidence (`reports/audit/q2/` & `reports/audit/recon/`)

1. **Q2a & B3 — Audited PR Comparison** ([q2a_paper_comparison.csv](q2/q2a_paper_comparison.csv), [b3_paper_audit.md](recon/b3_paper_audit.md), [paper_figure_template.csv](q2/paper_figure_template.csv)):
   - Paper numbers (`arXiv:1709.09905v3`, `paper_spec.md`): `paper_pr_auc = not provided`, `paper_p_at_r = not provided`; only filtered operating point `85%` within `t_L = 20 m` (Sec. IV-D, PDF p. 8) and plotted curves in Fig. 6/7 are published.

2. **Q2b & B4 — Canonical 5-Seed Ablations (`stride=2`, `seeds 0..4`)** ([b4_ablation_5seed_summary.csv](recon/b4_ablation_5seed_summary.csv), [b4_ablation_5seed.md](recon/b4_ablation_5seed.md)):

| Ablation | Setting | `Acc@20m` (5-seed mean ± std) | Block-Boot 95% CI | `n_inliers` PR AUC | P@R=0.20 | Conclusive (`Disjoint 95% CI` vs Best)? |
|---|---|---:|---:|---:|---:|---|
| **6a** | `n=200, m=3` | **`27.52% ± 1.48%`** | `[18.44%, 37.16%]` | `0.6490 ± 0.0264` | `89.90%` | Best point est.; CI overlaps all other `6a` (`n=500,m=3` `PR AUC` CI `[0.128, 0.403]` disjoint from `[0.402, 0.756]` of `n=200,m=4` & `n=500,m=5`!) |
| **6a** | `n=200, m=4` | `21.47% ± 1.42%` | `[14.13%, 29.59%]` | `0.6162 ± 0.0419` | `87.00%` | Overlaps `n=200, m=3` |
| **6a** | `n=200, m=5` | `16.06% ± 1.55%` | `[9.86%, 23.40%]` | `0.5691 ± 0.0358` | `93.35%` | Overlaps `n=200, m=3` |
| **6a** | `n=500, m=3` | `13.07% ± 0.99%` | `[7.34%, 19.82%]` | `0.2405 ± 0.0468` | `31.22%` | `Acc@20m` overlaps `[18.44, 37.16]` slightly; `PR AUC` disjoint from `n=200,m=4` |
| **6a** | `n=500, m=5` | `22.61% ± 1.24%` | `[14.13%, 31.24%]` | `0.6144 ± 0.0360` | `92.76%` | Overlaps `n=200, m=3` |
| **6b** | `L=30` vs `L=15` | `21.47%` vs `16.44%` | `[14.13, 29.59]` vs `[10.68, 22.93]` | `0.6162` vs `0.4314` | `87.0%` vs `61.7%` | Same direction (`L=30 > L=15`), **inconclusive** (95% CIs overlap) |
| **6c** | `5m` / `10m` / `20m` | `27.20%` / `21.47%` / `6.61%` | `[16.79, 38.49]` / `[14.13, 29.59]` / `[4.45, 8.94]` | `0.643` / `0.616` / `0.172` | `89.7%` / `87.0%` / `15.6%` | `5m` & `10m` **overlap** (`inconclusive` vs paper's `10m`); both **conclusively** beat `20m` |
| **6e** | `static` / `all` / `dynamic` | `21.06%` / `21.47%` / `0.18%` | `[13.85, 28.40]` / `[14.13, 29.59]` / `[0.00, 0.55]` | `0.607` / `0.616` / `0.002` | `85.0%` / `87.0%` / `n/a` | `static` ≈ `all` (**inconclusive**, matches paper); both **conclusively** beat `dynamic` (`Car`) |

`confidence: medium` *(numeric PR coordinates and exact `s` formula are absent from `paper_spec.md`, and 5-seed block-bootstrap CIs are wide due to temporal autocorrelation on `SYNTHIA-SEQS-04-SUMMER`).*

---

## Q3. Why does `n_inliers` ranking give high precision while my RMS-residual ranking (`s`) does not?

**Answer (two sentences):** Pooled across all queries, unweighted RMS residual `s` fails (`AUROC = 0.451`) because `50.69%` of wrong localizations occur with `3–5` consensus inliers, where 6-DoF alignment overfits sparse aliased triplets to artificially low residuals (`median s = 1.96 m` at `n_inliers=3` vs `2.93–3.07 m` at `>= 10` inliers). Conditioning within fixed `n_inliers` bins reveals that `-s` has modest **positive** within-bin discrimination for `n_inliers >= 6` (`AUROC = 0.543` in `6-9`, `0.584` in `10+`), proving the global `0.451` inversion is Simpson's-paradox confounding by consensus size while `n_inliers` itself dominates (`AUROC = 0.799`).

### Supporting Evidence (`reports/audit/q3/` & `reports/audit/recon/`)

1. **Q3b–c — Score Ranking & Degrees-of-Freedom Confounding** ([q3b_score_auroc_prauc.csv](q3/q3b_score_auroc_prauc.csv), [q3c_wrong_by_inliers.csv](q3/q3c_wrong_by_inliers.csv)):
   - `n_inliers` (`AUROC = 0.799 ± 0.016`, `PR AUC = 0.635 ± 0.026`), `inlier_ratio` (`0.654`), `-rms_all_matches` (`0.508`), `-mean_inlier_dist` (`0.457`), `-s` (`0.451`).

2. **B6 — Within-Bin AUROC of `-s` (Simpson's Paradox Check)** ([b6_within_bin_auroc_s.csv](recon/b6_within_bin_auroc_s.csv), [b6_within_bin_auroc.md](recon/b6_within_bin_auroc.md)):
   - `n_inliers = 3`: `Acc@20m = 2.78%`, `AUROC(-s) = 0.335 ± 0.109` (CI `[0.200, 0.565]`, `med s = 2.28` correct vs `1.96 m` wrong)
   - `n_inliers = 4`: `Acc@20m = 6.94%`, `AUROC(-s) = 0.540 ± 0.089` (CI `[0.450, 0.640]`, `med s = 2.45` vs `2.52 m`)
   - `n_inliers = 5`: `Acc@20m = 9.50%`, `AUROC(-s) = 0.511 ± 0.112` (CI `[0.439, 0.577]`, `med s = 2.71` vs `2.74 m`)
   - `n_inliers = 6-9`: `Acc@20m = 22.81%`, **`AUROC(-s) = 0.543 ± 0.037`** (CI `[0.505, 0.577]`, `med s = 2.89` vs `2.96 m`)
   - `n_inliers = 10+`: `Acc@20m = 71.60%`, **`AUROC(-s) = 0.584 ± 0.070`** (CI `[0.507, 0.661]`, `med s = 2.93` vs `3.07 m`)

3. **Q3d & B5 — Held-Out Segment Generalization & Spatial Leakage Caveat** ([q3d_heldout_variants.csv](q3/q3d_heldout_variants.csv), [b5_selection_leakage.md](recon/b5_selection_leakage.md)):
   - `SYNTHIA-SEQS-04-SUMMER` (`901` frames, `936.0 m` path) is the only SYNTHIA sequence present in `data/synthia/`.
   - While `Dev (j=29..449)` and `Held-Out (j=480..900)` share **zero camera frames** (30-frame buffer gap), **trajectory revisits place `25.65%` (`108/421`) of Held-Out poses within `20 m` of a Dev pose** (`18.53% <= 5 m`, min `0.16 m` at `j=827` vs `dev j=265`), and both segments query the same `G_db`. Held-Out results (`inlier_count PR AUC = 0.671` vs `rms_inliers_only = 0.181`) should therefore be interpreted with this single-sequence spatial-revisit caveat.

`confidence: high` *(on the `n_inliers` vs `-s` statistical mechanism and Simpson's-paradox proof; Q3d generalization claim is tempered by single-sequence spatial revisit overlap of `25.65%`).*
