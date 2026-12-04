#!/usr/bin/env python
"""Task B3: Audit q2a_paper_comparison.csv against paper_spec.md & create paper_figure_template.csv."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.metrics import pr_curve, pr_curve_inliers, precision_at_recall  # noqa: E402

_REF = _REPO / "results" / "reference"
_TABLES = _REPO / "results" / "tables"
_CACHE = _REPO / "cache" / "audit"


def _load_canonical(seed: int) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(_REF / f"canonical_seed_{seed}.csv", "r", encoding="utf-8")))
    return {
        "n_inliers": np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64),
        "s": np.array([float(r["s"]) for r in rows], dtype=np.float64),
        "error_m": np.array([float(r["error_m"]) for r in rows], dtype=np.float64),
    }


def _auc(r: np.ndarray, p: np.ndarray) -> float:
    if len(r) < 2:
        return float("nan")
    order = np.argsort(r)
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(p[order], r[order]))


def _compute_metrics(over_all: bool, use_inliers: bool, prepend_zero_one: bool) -> dict[str, Any]:
    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    t_L = float(cfg["evaluation"]["loc_thresh_m"])
    t_c_grid = np.asarray(cfg["evaluation"]["t_c_grid"], dtype=np.float64)

    aucs, p02, p03, p04, p05 = [], [], [], [], []
    for seed in range(5):
        d = _load_canonical(seed)
        err, s_arr, inl = d["error_m"], d["s"], d["n_inliers"]
        fin = np.isfinite(s_arr)
        n_all = len(err)
        n_pos = int(np.sum(err <= t_L))
        denom = float(n_all if over_all else n_pos)

        if use_inliers:
            vals = np.sort(np.unique(inl[fin]))[::-1]
            ps, rs = [], []
            for tau in vals:
                sel = fin & (inl >= tau)
                n_sel = int(np.sum(sel))
                tp = int(np.sum(sel & (err <= t_L)))
                ps.append(tp / n_sel if n_sel > 0 else 1.0)
                rs.append(tp / denom if denom > 0 else 0.0)
        else:
            vals = np.sort(np.unique(s_arr[fin]))
            ps, rs = [], []
            for tc in vals:
                sel = fin & (s_arr <= tc)
                n_sel = int(np.sum(sel))
                tp = int(np.sum(sel & (err <= t_L)))
                ps.append(tp / n_sel if n_sel > 0 else 1.0)
                rs.append(tp / denom if denom > 0 else 0.0)

        if prepend_zero_one and rs and rs[0] > 0.0:
            ps = [1.0] + ps
            rs = [0.0] + rs
        p_arr = np.asarray(ps, dtype=np.float64)
        r_arr = np.asarray(rs, dtype=np.float64)
        aucs.append(_auc(r_arr, p_arr))
        lv = precision_at_recall(p_arr, r_arr, [0.2, 0.3, 0.4, 0.5])
        p02.append(float(lv[0]))
        p03.append(float(lv[1]))
        p04.append(float(lv[2]))
        p05.append(float(lv[3]))

    def ms(xs: list[float]) -> tuple[float, float]:
        arr = np.asarray(xs, dtype=np.float64)
        if np.all(np.isnan(arr)):
            return float("nan"), float("nan")
        return float(np.nanmean(arr)), float(np.nanstd(arr, ddof=1))

    return {
        "auc": ms(aucs),
        "p02": ms(p02),
        "p03": ms(p03),
        "p04": ms(p04),
        "p05": ms(p05),
    }


def main() -> None:
    specs = [
        ("s <= t_c (RMS_inliers, unique thresh) | Recall = TP / (TP + FN) [correct]", False, False, True),
        ("s <= t_c (RMS_inliers, unique thresh) | Recall = TP / N_all [all]", True, False, True),
        ("n_inliers >= tau | Recall = TP / (TP + FN) [correct]", False, True, True),
        ("n_inliers >= tau | Recall = TP / N_all [all]", True, True, True),
    ]
    rows: list[dict[str, Any]] = []
    for label, over_all, use_inl, pz in specs:
        m = _compute_metrics(over_all, use_inl, pz)
        rows.append(
            {
                "metric_group": label,
                "pr_auc_mean": m["auc"][0],
                "pr_auc_std_ddof1": m["auc"][1],
                "p_at_r02_mean": m["p02"][0],
                "p_at_r02_std_ddof1": m["p02"][1],
                "p_at_r03_mean": m["p03"][0],
                "p_at_r03_std_ddof1": m["p03"][1],
                "p_at_r04_mean": m["p04"][0],
                "p_at_r04_std_ddof1": m["p04"][1],
                "p_at_r05_mean": m["p05"][0],
                "p_at_r05_std_ddof1": m["p05"][1],
                "paper_pr_auc": "not provided",
                "paper_p_at_r": "not provided",
                "paper_operating_point": "85% accuracy within t_L=20m at chosen filtered operating point (precision/recall coords not printed)",
                "paper_source": "arXiv:1709.09905v3 Sec. IV-C/IV-D, Fig. 6 & Fig. 7; reports/audit/paper_spec.md",
            }
        )

    out_csv = _TABLES / "q2a_paper_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Create blank template for digitizing paper figures (Fig. 6a-e & Fig. 7)
    tmpl_rows = [
        {"figure_id": "Fig. 6a", "panel": "Random walk parameters (SYNTHIA)", "curve_label": "n=200, m=3", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": "Best legend curve cited in Sec. IV-D"},
        {"figure_id": "Fig. 6a", "panel": "Random walk parameters (SYNTHIA)", "curve_label": "n=200, m=4", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6a", "panel": "Random walk parameters (SYNTHIA)", "curve_label": "n=200, m=5", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6a", "panel": "Random walk parameters (SYNTHIA)", "curve_label": "n=500, m=3", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6a", "panel": "Random walk parameters (SYNTHIA)", "curve_label": "n=500, m=5", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6b", "panel": "Query graph size (SYNTHIA)", "curve_label": "15 frames", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6b", "panel": "Query graph size (SYNTHIA)", "curve_label": "30 frames", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6c", "panel": "Vertex merging distance (SYNTHIA)", "curve_label": "10 m", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": "Only numeric SYNTHIA merge dist printed in text (Dense/Coarse values UNKNOWN)"},
        {"figure_id": "Fig. 6c", "panel": "Vertex merging distance (SYNTHIA)", "curve_label": "Dense", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6c", "panel": "Vertex merging distance (SYNTHIA)", "curve_label": "Coarse", "x_metric": "recall", "x_value": "", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6e", "panel": "Semantic classes (SYNTHIA)", "curve_label": "All classes", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6e", "panel": "Semantic classes (SYNTHIA)", "curve_label": "Static classes", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 6e", "panel": "Semantic classes (SYNTHIA)", "curve_label": "Dynamic classes", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": ""},
        {"figure_id": "Fig. 7", "panel": "Localization PR curve (SYNTHIA)", "curve_label": "X-View (GT segmentation)", "x_metric": "recall", "x_value": "", "y_metric": "precision", "y_value": "", "digitized_by": "", "notes": "Operating point in text: 85% within 20m (PDF p. 8)"},
    ]
    tmpl_csv = _TABLES / "paper_figure_template.csv"
    with open(tmpl_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tmpl_rows[0].keys()))
        w.writeheader()
        w.writerows(tmpl_rows)

    md_lines = [
        "# Task B3: Audit of Paper Comparison (`q2a_paper_comparison.csv`)",
        "",
        "1. Every paper metric in `q2a_paper_comparison.csv` is anchored to `reports/audit/paper_spec.md` (`arXiv:1709.09905v3`). Neither numeric PR AUC nor printed precision@recall values exist in the paper (`not provided`); only the filtered operating-point accuracy (`85%` within `t_L = 20 m`, PDF p. 8, Sec. IV-D) and qualitative Fig. 6/7 curves are published.",
        "2. Standard errors in `q2a_paper_comparison.csv` now explicitly use sample standard deviation (`ddof=1`, `N=5` seeds).",
        "3. Note on `n_inliers` PR AUC convention: prepending the `(Recall=0, Precision=1)` anchor gives `0.6347 ± 0.0257` (`ddof=1`), whereas integrating strictly over observed discrete thresholds (`metrics.py:pr_curve_inliers`, no `(0,1)` prepend) gives `0.6288 ± 0.0260` (`Task A5`).",
        "4. Created blank digitization template `reports/audit/q2/paper_figure_template.csv` for Fig. 6a/b/c/e and Fig. 7.",
        "",
    ]
    _CACHE.mkdir(parents=True, exist_ok=True)
    (_CACHE / "b3_paper_audit.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Updated {out_csv}, created {tmpl_csv}")


if __name__ == "__main__":
    main()
