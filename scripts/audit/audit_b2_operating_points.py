#!/usr/bin/env python
"""Task B2: Operating points with exact discrete achieved recall & identity check.

Reads ``reports/audit/recon/canonical_seed_0..4.csv`` and verifies the exact
per-seed identity ``accepted_fraction == achieved_recall * acc20 / precision``
for both target recall operating points (R=0.05..0.50) and integer ``tau`` thresholds.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parent.parent.parent
_REF = _REPO / "results" / "reference"
_TABLES = _REPO / "results" / "tables"
_CACHE = _REPO / "cache" / "audit"

LOC_THRESH_M = 20.0
TARGETS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]


def _load_seed(seed: int) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(_REF / f"canonical_seed_{seed}.csv", "r", encoding="utf-8")))
    return {
        "n_inliers": np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64),
        "s": np.array([float(r["s"]) for r in rows], dtype=np.float64),
        "error_m": np.array([float(r["error_m"]) for r in rows], dtype=np.float64),
    }


def _eval_mask(err: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    n = float(len(err))
    pos = err <= LOC_THRESH_M
    p_total = float(np.sum(pos))
    acc20 = p_total / n
    n_acc = float(np.sum(mask))
    tp = float(np.sum(mask & pos))
    accepted_frac = n_acc / n
    prec = tp / n_acc if n_acc > 0 else 1.0
    rec_correct = tp / p_total if p_total > 0 else 0.0
    rec_all = tp / n
    rhs = (rec_correct * acc20 / prec) if prec > 0 else 0.0
    id_err = abs(accepted_frac - rhs)
    return {
        "accepted_frac": accepted_frac,
        "precision": prec,
        "achieved_recall_correct": rec_correct,
        "achieved_recall_all": rec_all,
        "unfiltered_acc20": acc20,
        "identity_rhs": rhs,
        "identity_abs_err": id_err,
    }


def main() -> None:
    seeds = [_load_seed(s) for s in range(5)]
    op_rows: list[dict[str, Any]] = []

    # 1. Target recall grid (over_correct) for n_inliers >= tau and s <= t_c
    for score_name in ["n_inliers >= tau", "s <= t_c"]:
        for target_r in TARGETS:
            per_seed_stats = []
            taus = []
            for d in seeds:
                fin = np.isfinite(d["s"])
                pos = d["error_m"] <= LOC_THRESH_M
                p_total = int(np.sum(pos))
                if score_name.startswith("n_inliers"):
                    cands = np.sort(np.unique(d["n_inliers"][fin]))[::-1]
                    chosen_m = None
                    chosen_t = float("nan")
                    for tau in cands:
                        m = fin & (d["n_inliers"] >= tau)
                        rec = np.sum(m & pos) / float(p_total)
                        if rec >= target_r:
                            chosen_m = m
                            chosen_t = float(tau)
                            break
                else:
                    # Increasing t_c
                    cands = np.sort(np.unique(d["s"][fin]))
                    chosen_m = None
                    chosen_t = float("nan")
                    for tc in cands:
                        m = fin & (d["s"] <= tc)
                        rec = np.sum(m & pos) / float(p_total)
                        if rec >= target_r:
                            chosen_m = m
                            chosen_t = float(tc)
                            break
                taus.append(chosen_t)
                per_seed_stats.append(_eval_mask(d["error_m"], chosen_m))

            mean_rec = float(np.mean([s["achieved_recall_correct"] for s in per_seed_stats]))
            mean_acc = float(np.mean([s["unfiltered_acc20"] for s in per_seed_stats]))
            mean_prec = float(np.mean([s["precision"] for s in per_seed_stats]))
            mean_af = float(np.mean([s["accepted_frac"] for s in per_seed_stats]))
            max_id_err = float(np.max([s["identity_abs_err"] for s in per_seed_stats]))
            op_rows.append(
                {
                    "mode": "target_recall",
                    "score": score_name,
                    "target_recall": target_r,
                    "threshold_mean": float(np.mean(taus)),
                    "threshold_min": float(np.min(taus)),
                    "threshold_max": float(np.max(taus)),
                    "achieved_recall_correct_mean": mean_rec,
                    "achieved_recall_correct_std": float(np.std([s["achieved_recall_correct"] for s in per_seed_stats], ddof=1)),
                    "achieved_recall_all_mean": float(np.mean([s["achieved_recall_all"] for s in per_seed_stats])),
                    "precision_mean": mean_prec,
                    "precision_std": float(np.std([s["precision"] for s in per_seed_stats], ddof=1)),
                    "accepted_frac_mean": mean_af,
                    "accepted_frac_std": float(np.std([s["accepted_frac"] for s in per_seed_stats], ddof=1)),
                    "mean_ratio_rhs": mean_rec * mean_acc / mean_prec,
                    "max_per_seed_identity_abs_err": max_id_err,
                }
            )

    # 2. Exact fixed integer thresholds tau for n_inliers >= tau
    for tau in range(18, 5, -1):
        per_seed_stats = []
        for d in seeds:
            m = np.isfinite(d["s"]) & (d["n_inliers"] >= tau)
            per_seed_stats.append(_eval_mask(d["error_m"], m))
        mean_rec = float(np.mean([s["achieved_recall_correct"] for s in per_seed_stats]))
        mean_acc = float(np.mean([s["unfiltered_acc20"] for s in per_seed_stats]))
        mean_prec = float(np.mean([s["precision"] for s in per_seed_stats]))
        mean_af = float(np.mean([s["accepted_frac"] for s in per_seed_stats]))
        max_id_err = float(np.max([s["identity_abs_err"] for s in per_seed_stats]))
        op_rows.append(
            {
                "mode": "fixed_tau",
                "score": f"n_inliers >= {tau}",
                "target_recall": float("nan"),
                "threshold_mean": float(tau),
                "threshold_min": float(tau),
                "threshold_max": float(tau),
                "achieved_recall_correct_mean": mean_rec,
                "achieved_recall_correct_std": float(np.std([s["achieved_recall_correct"] for s in per_seed_stats], ddof=1)),
                "achieved_recall_all_mean": float(np.mean([s["achieved_recall_all"] for s in per_seed_stats])),
                "precision_mean": mean_prec,
                "precision_std": float(np.std([s["precision"] for s in per_seed_stats], ddof=1)),
                "accepted_frac_mean": mean_af,
                "accepted_frac_std": float(np.std([s["accepted_frac"] for s in per_seed_stats], ddof=1)),
                "mean_ratio_rhs": (mean_rec * mean_acc / mean_prec) if mean_prec > 0 else float("nan"),
                "max_per_seed_identity_abs_err": max_id_err,
            }
        )

    csv_path = _TABLES / "b2_operating_points.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(op_rows[0].keys()))
        w.writeheader()
        w.writerows(op_rows)

    md = [
        "# Task B2: Operating Points, Discrete Achieved Recall & Identity Check",
        "",
        "- **Algebraic identity checked per seed**: `accepted_fraction == achieved_recall_correct * unfiltered_acc20 / precision`",
        f"- **Maximum per-seed identity residual across all rows**: `{max(r['max_per_seed_identity_abs_err'] for r in op_rows):.3e}`",
        "",
        "## 1. Discrete Target Recall Operating Points (`R = 0.05 .. 0.50`)",
        "",
        "Because `n_inliers` is discrete, hitting `recall >= R_target` overshoots `R_target` (e.g., at `R_target = 0.20`, achieved discrete recall is `24.45%`, which gives `0.2445 * 0.2271 / 0.8721 = 6.37%` vs exact seed-mean `6.44%`, NOT `0.20 * 0.2271 / 0.8721 = 5.21%`).",
        "",
        "| Score | Target R | Thresh mean [min..max] | Achieved R (correct) | Achieved R (all) | Precision (Acc among accepted) | Accepted frac | Max per-seed `|LHS-RHS|` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in op_rows:
        if r["mode"] != "target_recall":
            continue
        t_str = f"{r['threshold_mean']:.2f} [{r['threshold_min']:.2f}..{r['threshold_max']:.2f}]"
        md.append(
            f"| {r['score']} | {r['target_recall']:.2f} | {t_str} | "
            f"{r['achieved_recall_correct_mean']*100:.2f}% ± {r['achieved_recall_correct_std']*100:.2f}% | "
            f"{r['achieved_recall_all_mean']*100:.2f}% | "
            f"{r['precision_mean']*100:.2f}% ± {r['precision_std']*100:.2f}% | "
            f"{r['accepted_frac_mean']*100:.2f}% ± {r['accepted_frac_std']*100:.2f}% | "
            f"{r['max_per_seed_identity_abs_err']:.2e} |"
        )
    md.extend(
        [
            "",
            "## 2. Fixed Integer Thresholds (`n_inliers >= tau`)",
            "",
            "| Rule | Achieved R (correct) | Achieved R (all) | Precision | Accepted frac | Max per-seed `|LHS-RHS|` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in op_rows:
        if r["mode"] != "fixed_tau":
            continue
        md.append(
            f"| `{r['score']}` | {r['achieved_recall_correct_mean']*100:.2f}% | "
            f"{r['achieved_recall_all_mean']*100:.2f}% | "
            f"{r['precision_mean']*100:.2f}% ± {r['precision_std']*100:.2f}% | "
            f"{r['accepted_frac_mean']*100:.2f}% ± {r['accepted_frac_std']*100:.2f}% | "
            f"{r['max_per_seed_identity_abs_err']:.2e} |"
        )
    md.append("")
    md_path = _CACHE / "b2_operating_points.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Saved {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
