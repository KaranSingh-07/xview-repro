# Audit of Errors & Misleading Claims in Existing Reports

Strictly read-only verification against `reports/results_vs_paper.md`, `reports/audit/baseline/*`, `reports/audit/timing_baseline.json`, `reports/audit/graph_stats_summary.json`, `tests/test_phase4.py`, and `arXiv:1709.09905v3` (Gawel et al., RA-L 2018). **No existing report files were altered.**

---

## Verified Discrepancies (i)–(ix)

### (i) Paper's `85%` is a PR operating-point accuracy placed in an unfiltered `Acc@20m` row
- **Where wrong**: `reports/results_vs_paper.md:15` compares our unfiltered 100%-attempt accuracy (`17.45% ± 0.73%` over all `872` queries; `99.7%` accepted with `n_inliers >= 3`) directly against X-View's **`85%`** in the `"Success rate within 20 m (Acc@20m all / accepted)"` row.
- **Fact (`arXiv:1709.09905v3` article p. 7 / PDF p. 8, Sec. IV-D & Fig. 7 caption)**:
  > *"On the **considered operation point of the PR curve**, X-View achieves a localization accuracy of 85 % within 30 m on Airsim, and **85 % on SYNTHIA within 20 m**."*
  Thus the paper's `85%` is **precision/accuracy on accepted localizations at a chosen PR operating point** (high-precision low/moderate-recall dot in Fig. 7a/7c), NOT unfiltered localization across all queries.

### (ii) Fabricated / wrong "Paper Table I" timing values in Section 3
- **Where wrong**: `reports/results_vs_paper.md:54-59` lists `"Real-time (~tens of ms incl. CNN / blob step)"`, `"Few ms"` for `G_q`, `"~10–30 ms"` for random walks, `"Few ms"` for matching, `"~10–50 ms"` for back-end, and `"< 200 ms"` Total.
- **Fact (`arXiv:1709.09905v3` article p. 7 / PDF p. 8, Table I on SYNTHIA, Intel Xeon E3-1226 @ 3.30GHz, 1 core)**:
  - Blob extraction: **`2.73 ± 0.65 ms`**
  - Construction of $G_q$: **`337.39 ± 92.81 ms`** (90.9% of total runtime, NOT `"Few ms"`)
  - Random Walks Generation: **`1.38 ± 0.82 ms`**
  - Matching $G_q$ to $G_{db}$: **`7.30 ± 4.51 ms`**
  - Localization Back-End: **`22.50 ± 9.71 ms`**
  - **Total**: **`371.3 ± 108.5 ms`** (nearly double the reported `"< 200 ms"`).

### (iii) `n_inliers` precision at `R=0.30` is `54.96%` in one row vs. `66.5%` in the next row
- **Where misleading**: `reports/results_vs_paper.md:19-20` lists `n_inliers >= tau Precision @ Recall = 0.30` = **`54.96% ± 8.05%`**, and immediately below lists `n_inliers >= tau Accepted Success @ 20 m (R ≈ 0.3 op. point)` = **`66.5% ± 9.6%`** without clarifying that four of five seeds were evaluated at `R < 0.30`.
- **Exact CSV verification (`reports/audit/baseline/full_seed_0..4.csv` + `scripts/make_figs.py:194-196`)**:
  - `precision_at_recall(p, r, [0.3])` evaluates `max(prec[rec >= 0.30])`: `[61.96%, 45.04%, 45.24%, 60.24%, 62.34%]` -> mean **`54.96% ± 8.05%`**.
  - `make_figs.py:194` uses `argmin(|rec - 0.30|)` over integer `tau`:
    - `seed=0`: `tau=11` -> `R_actual = 27.81%`, `n_acc = 52`, `Acc@20m = 80.77%`
    - `seed=1`: `tau=10` -> `R_actual = 27.50%`, `n_acc = 77`, `Acc@20m = 57.14%`
    - `seed=2`: `tau=10` -> `R_actual = 26.92%`, `n_acc = 71`, `Acc@20m = 59.15%`
    - `seed=3`: `tau=10` -> `R_actual = 32.68%`, `n_acc = 83`, `Acc@20m = 60.24%`
    - `seed=4`: `tau=11` -> `R_actual = 27.66%`, `n_acc = 52`, `Acc@20m = 75.00%`
    - Mean = **`66.46% ± 9.64%`** (`66.5% ± 9.6%`). Because discrete integer `tau` jumps around `R = 0.30`, picking the closest `R` drops 4/5 seeds to `R ≈ 0.27`, where precision is +11.5 pp higher.

### (iv) Wrong citation to `Fig. 5` for PR curve precision values
- **Where wrong**: `reports/results_vs_paper.md:18` cites `"High (~0.8–0.9+ in Fig. 5)"`.
- **Fact (`arXiv:1709.09905v3` article p. 4 / PDF p. 5)**: **Fig. 5** shows **qualitative sample images** (RGB, depth, semantic segmentation) for SYNTHIA, AdapNet, Airsim, and StreetView. SYNTHIA PR curves and operating points appear in **Fig. 6** (`article p. 6`) and **Fig. 7a–b** (`article p. 6–7`).

### (v) Fig. 6c and Fig. 6e claimed as `"Yes"` trend matches when they contradict/misstate the paper
- **Fig. 6c (`reports/results_vs_paper.md:71,80`)**: Claims `"Yes: finer landmark merging (5 m) preserves spatial geometry and substantially outperforms 10 m and 20 m"`.
  - **Fact (`arXiv:1709.09905v3` article p. 6 / PDF p. 7, Sec. IV-D)**: Explicitly reports **"Our best performing results were obtained with a vertex merging distance of 10 m for the SYNTHIA dataset, and 15 m for Airsim and StreetView"**, and warns coarseness cannot be reduced arbitrarily because it leads to **over-segmentation**. Our `5 m > 10 m > 20 m` ordering (`25.69% > 19.72% > 8.03%`) **disagrees** with the paper's `10 m` optimum.
- **Fig. 6e (`reports/results_vs_paper.md:72,80`)**: Claims `"Yes: static classes perform best, dynamic-only fails completely (0.23%), and adding dynamic Car vertices slightly degrades static (24.08% → 21.79%)"`.
  - **Fact (`arXiv:1709.09905v3` article p. 6–7 / PDF p. 7–8, Sec. IV-D)**: Explicitly writes **"Here, the results are not conclusive on the SYNTHIA dataset and more evaluations will be needed in the future"**, and Paper Fig. 6e shows `Dynamic objects` achieving ~`0.4` precision at low recall rather than `0.23%` near-zero collapse.

### (vi) Additional error: `ablation_6c_merge_dist.csv` timing outlier & `t_blob_ms = 0.0` in all ablation CSVs
- **Evidence**: `reports/ablation_6c_merge_dist.csv:15-27` records `mean_t_total_ms = 119,499.76 ms` (`119.5 s`/query!) for `merge=10m`, whereas the identical configuration in `ablation_6a_nm.csv:15` (`"n=200, m=4"`) took `824.04 ms` and `ablation_6b_query_len.csv:15` (`"L=30 frames"`) took `870.21 ms` (~140× artifact, likely system sleep/pause). Furthermore, `scripts/run_phase5.py:382` runs ablations with `seq_cache=cache` and default `measure_blob_time=False`, so all `mean_t_total_ms` entries in `ablation_6*.csv` omit blob extraction (`t_blob_ms = 0.0`).

### (vii) Additional discrepancy: Stage A vs. Stage B comparison mixes class sets and GN initializations
- **Evidence (`reports/results_vs_paper.md:27-44`, `reports/stage_b_summary.yaml:4-12,78-79`)**: `stage_b_seed0_stride2.csv` evaluated `kept_ids = [2, 3, 4, 5, 6, 7, 8, 9]` (`G_db` `V=1210, E=9102`), whereas the Stage A comparison baseline was sliced from `reports/full_seed_0.csv`, which was generated under pre-fix `kept_ids = [2, 3, 4, 5, 6, 7, 8, 15]` (`V=1178, E=8437`) and pre-fix `refine_gauss_newton` (`t = np.mean(P_db, axis=0)`). While `results_vs_paper.md:44` includes a footnote, the Stage A vs. Stage B delta (`+2.52 pp Acc@20m`, `+0.0864 PR AUC`) conflates back-end change with class-15-to-class-9 replacement.

### (viii) Additional error: Stage B synthetic error bound & `t_c_grid` recall explanation
- **Evidence**: `reports/results_vs_paper.md:81` states `"Stage A and Stage B recover poses to < 0.1 m (100% success)"` in `tests/test_phase4.py`. Actually, `tests/test_phase4.py:405` tests Stage B against `< 0.25 m` (`assert loc_error(est.T_db_cam_j, T_w_cams[3]) < 0.25`), not `< 0.1 m` (`< 0.1 m` at `test_phase4.py:287` applies only to the synthetic Stage A oracle run).
- **Evidence**: `reports/results_vs_paper.md:21` claims `"(t_c_grid capped at R=0.1745)"`. Actually, `0.1745` (`17.45%`) is the ceiling of **`TP / N`** (`metrics.py:158`) across all 872 queries, whereas using `recall = TP / (TP + FN)` over positives (`errors <= 20 m`, `audit/05_metrics.md:28`), `t_c = 15.0` reaches **`100.00%` recall** because 99.7% of queries pass `s <= 15.0`.
- **Evidence**: `reports/table1_timing.yaml` (`1117.28 ms`) mixed 1-frame `blob_ms_mean` (`300.95 ms`) with 30-frame window times (`816.33 ms`) without warm-up or `MKL_NUM_THREADS=1`/`OPENBLAS_NUM_THREADS=1`. Controlled single-threaded timing (`scripts/bench_timing.py`, 3 warm-up + 30 windows) separates Variant `(b2)` cached (`980.56 ms` incremental) vs. Variant `(b1)` 30-frame recomputed (`8,117.07 ms`).

### (ix) Additional discrepancy: Assumption A8 (`20–40` vertices) vs. measured `G_q` size
- **Evidence (`docs/assumptions.md:16`, `reports/audit/graph_stats_summary.md`)**: `docs/assumptions.md` A8 justifies `merge_dist_m = 10.0 m` as *"keep[ing] ~20–40 vertices per 30-frame window"*. Measuring all `N = 872` stride-1 windows (`scripts/audit_graph_stats.py`) reveals `G_q` has **mean `63.53 ± 35.43`** vertices, **median `59.0`**, range `[9, 182]`, with only **`18.6%`** inside `[20, 40]` and **`74.2%` above `40` vertices** (`p95 = 138.0`).
