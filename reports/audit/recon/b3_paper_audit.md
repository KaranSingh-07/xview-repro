# Task B3: Audit of Paper Comparison (`q2a_paper_comparison.csv`)

1. Every paper metric in `q2a_paper_comparison.csv` is anchored to `reports/audit/paper_spec.md` (`arXiv:1709.09905v3`). Neither numeric PR AUC nor printed precision@recall values exist in the paper (`not provided`); only the filtered operating-point accuracy (`85%` within `t_L = 20 m`, PDF p. 8, Sec. IV-D) and qualitative Fig. 6/7 curves are published.
2. Standard errors in `q2a_paper_comparison.csv` now explicitly use sample standard deviation (`ddof=1`, `N=5` seeds).
3. Note on `n_inliers` PR AUC convention: prepending the `(Recall=0, Precision=1)` anchor gives `0.6347 ± 0.0257` (`ddof=1`), whereas integrating strictly over observed discrete thresholds (`metrics.py:pr_curve_inliers`, no `(0,1)` prepend) gives `0.6288 ± 0.0260` (`Task A5`).
4. Created blank digitization template `reports/audit/q2/paper_figure_template.csv` for Fig. 6a/b/c/e and Fig. 7.
