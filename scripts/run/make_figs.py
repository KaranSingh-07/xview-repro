#!/usr/bin/env python
"""
make_figs.py – Generate publication-style X-View Phase 5 figures from CSV/YAML outputs.

Generates:
  * ``reports/fig_main_pr_success.png``  – 5-seed mean ± std PR curve and Success curve (Fig. 5 style)
  * ``reports/fig6a_descriptor_nm.png``  – PR curves for descriptor (n, m) sweep (Fig. 6a)
  * ``reports/fig6b_query_length.png``   – PR curves for query window length 15 vs. 30 (Fig. 6b)
  * ``reports/fig6c_merge_dist.png``     – PR curves for merge distance 5, 10, 20 m (Fig. 6c)
  * ``reports/fig6e_class_groups.png``   – PR curves for static / dynamic / all classes (Fig. 6e)

Usage
-----
    python scripts/make_figs.py [--reports reports]
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.metrics import pr_curve_inliers, precision_at_recall  # noqa: E402


_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
_COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]


def load_ablation_csv(csv_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, dict]]:
    """Read an ablation CSV into ``setting -> (recall, precision, meta)``."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    with open(csv_path, "r") as fh:
        for row in csv.DictReader(fh):
            grouped[row["setting"]].append(row)

    out: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}
    for setting, rows in grouped.items():
        rows_sorted = sorted(rows, key=lambda r: float(r["t_c_m"]))
        rec = np.array([float(r["recall"]) for r in rows_sorted], dtype=np.float64)
        prec = np.array([float(r["precision"]) for r in rows_sorted], dtype=np.float64)
        meta = {
            "success_20m": float(rows_sorted[0]["success_20m"]),
            "db_vertices": int(rows_sorted[0]["db_vertices"]),
            "mean_t_total_ms": float(rows_sorted[0]["mean_t_total_ms"]),
        }
        out[setting] = (rec, prec, meta)
    return out


def plot_pr_ablation(
    csv_path: Path,
    title: str,
    out_path: Path,
) -> None:
    """Plot PR curves in X-View paper style from one ablation CSV."""
    curves = load_ablation_csv(csv_path)
    fig, ax = plt.subplots(figsize=(6.2, 4.8))

    for idx, (label, (rec, prec, meta)) in enumerate(curves.items()):
        colour = _COLOURS[idx % len(_COLOURS)]
        marker = _MARKERS[idx % len(_MARKERS)]
        ax.plot(
            rec,
            prec,
            marker=marker,
            markersize=4.5,
            linewidth=1.8,
            color=colour,
            label=f"{label} (Succ@20m={100*meta['success_20m']:.1f}%)",
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


def _pr_curve_s_pos_recall(
    errors: np.ndarray,
    s: np.ndarray,
    t_L: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dense PR curve sweeping RMS residual ``s <= t_c`` with ``recall = TP/(TP+FN)``."""
    pos = errors <= t_L
    p_total = int(pos.sum())
    finite_mask = np.isfinite(s)
    thresholds = np.unique(s[finite_mask])
    thresholds.sort()

    prec = np.empty(len(thresholds), dtype=np.float64)
    rec = np.empty(len(thresholds), dtype=np.float64)
    for idx, t_c in enumerate(thresholds):
        acc = finite_mask & (s <= t_c)
        n_acc = int(acc.sum())
        tp = int((acc & pos).sum())
        prec[idx] = (tp / float(n_acc)) if n_acc > 0 else 1.0
        rec[idx] = (tp / float(p_total)) if p_total > 0 else 0.0
    return prec, rec, thresholds


def _pr_auc(prec: np.ndarray, rec: np.ndarray) -> float:
    """Compute trapezoidal area under precision-recall curve (recall ascending)."""
    if len(rec) == 0:
        return 0.0
    if rec[0] > 0.0:
        r_int = np.concatenate([[0.0], rec])
        p_int = np.concatenate([[prec[0]], prec])
    else:
        r_int = rec
        p_int = prec
    return float(np.trapezoid(p_int, r_int))


def _pr_envelope_on_grid(
    prec: np.ndarray,
    rec: np.ndarray,
    r_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate precision upper envelope ``max(prec[rec >= r])`` on ``r_grid``."""
    out = np.full(len(r_grid), np.nan, dtype=np.float64)
    for k, rt in enumerate(r_grid):
        m = rec >= rt
        if np.any(m):
            out[k] = float(np.max(prec[m]))
    return out


def plot_main_pr_and_success(summary_yaml: Path, out_path: Path) -> None:
    """Plot 5-seed PR curves (``n_inliers >= tau`` and ``s <= t_c``) and Success@R~0.3."""
    with open(summary_yaml, "r") as fh:
        agg = yaml.safe_load(fh)

    t_L = float(agg["t_L_m"])
    d_grid = np.asarray(agg["success_grid_m"], dtype=np.float64)
    seed_csvs = sorted(summary_yaml.parent.glob("full_seed_*.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    if seed_csvs:
        rec_common = np.linspace(0.0, 1.0, 201)
        env_inl_list, env_s_list = [], []
        p02_inl_list, p02_s_list = [], []
        auc_inl_list, auc_s_list = [], []
        cond_inl_r03_list, cond_s_r03_list = [], []

        for csv_p in seed_csvs:
            with open(csv_p, "r", newline="") as fh:
                rows = list(csv.DictReader(fh))
            err = np.array([float(r["error_m"]) for r in rows], dtype=np.float64)
            s_vals = np.array([float(r["s"]) for r in rows], dtype=np.float64)
            n_inl = np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64)

            max_inl = int(np.max(n_inl[np.isfinite(s_vals)])) if np.any(np.isfinite(s_vals)) else 3
            tau_grid = np.arange(max_inl, 2, -1, dtype=np.int64)

            p_i, r_i, used_tau = pr_curve_inliers(err, n_inl, s_vals, tau_grid, t_L=t_L)
            p_s, r_s, used_tc = _pr_curve_s_pos_recall(err, s_vals, t_L=t_L)

            env_inl_list.append(_pr_envelope_on_grid(p_i, r_i, rec_common))
            env_s_list.append(_pr_envelope_on_grid(p_s, r_s, rec_common))
            p02_inl_list.append(float(precision_at_recall(p_i, r_i, [0.2])[0]))
            p02_s_list.append(float(precision_at_recall(p_s, r_s, [0.2])[0]))
            auc_inl_list.append(_pr_auc(p_i, r_i))
            auc_s_list.append(_pr_auc(p_s, r_s))

            # Operating point closest to recall = 0.30 for Success vs. Distance
            idx_i03 = int(np.argmin(np.abs(r_i - 0.3)))
            acc_i03 = np.isfinite(s_vals) & (n_inl >= int(used_tau[idx_i03]))
            cond_inl_r03_list.append([float(np.mean(err[acc_i03] <= d)) for d in d_grid])

            idx_s03 = int(np.argmin(np.abs(r_s - 0.3)))
            acc_s03 = np.isfinite(s_vals) & (s_vals <= float(used_tc[idx_s03]))
            cond_s_r03_list.append([float(np.mean(err[acc_s03] <= d)) for d in d_grid])

        def _plot_env(env_list: list[np.ndarray], color: str, marker: str, label: str) -> None:
            mat = np.vstack(env_list)
            valid = np.all(np.isfinite(mat), axis=0)
            m = np.mean(mat[:, valid], axis=0)
            sd = np.std(mat[:, valid], axis=0)
            rx = rec_common[valid]
            ax1.plot(rx, m, color=color, linewidth=2.0, label=label)
            ax1.fill_between(rx, np.clip(m - sd, 0.0, 1.0), np.clip(m + sd, 0.0, 1.0), color=color, alpha=0.18)
            step = max(1, len(rx) // 10)
            ax1.plot(rx[::step], m[::step], linestyle="None", marker=marker, markersize=4.5, color=color)

        _plot_env(
            env_inl_list,
            "#1f77b4",
            "o",
            f"$n_{{\\mathrm{{inliers}}}} \\geq \\tau$ (P@R0.2={100*np.nanmean(p02_inl_list):.1f}%, AUC={np.mean(auc_inl_list):.3f})",
        )
        _plot_env(
            env_s_list,
            "#d62728",
            "^",
            f"$s \\leq t_c$ (P@R0.2={100*np.nanmean(p02_s_list):.1f}%, AUC={np.mean(auc_s_list):.3f})",
        )
        ax1.axvline(0.2, color="#666666", linestyle=":", linewidth=1.0)
        ax1.axvline(0.3, color="#666666", linestyle="--", linewidth=1.0, label="R=0.30 op. point")
        ax1.set_xlabel("Recall = TP / (TP + FN), Positive: error <= 20 m")
        ax1.set_ylabel("Precision = TP / |Accepted|")
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.05)
        ax1.set_title(f"Precision-Recall ($t_L={t_L:.0f}$ m, stride={agg['stride']}, 5 seeds)")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="best", fontsize=8.0)

        # Right: Success vs. Distance at R ~ 0.3 operating point (plus all-localized baseline)
        c_inl = 100.0 * np.asarray(cond_inl_r03_list, dtype=np.float64)
        c_s = 100.0 * np.asarray(cond_s_r03_list, dtype=np.float64)
        succ_all_m = 100.0 * np.asarray(agg["success_mean"], dtype=np.float64)

        m_i, s_i = c_inl.mean(axis=0), c_inl.std(axis=0)
        m_s, s_s = c_s.mean(axis=0), c_s.std(axis=0)
        idx20 = int(np.argmin(np.abs(d_grid - 20.0)))

        ax2.plot(d_grid, m_i, marker="o", markersize=4.5, linewidth=2.0, color="#1f77b4",
                 label=f"$n_{{\\mathrm{{inliers}}}}$ @ R≈0.3 (Acc@20m={m_i[idx20]:.1f}%±{s_i[idx20]:.1f}%)")
        ax2.fill_between(d_grid, np.clip(m_i - s_i, 0.0, 100.0), np.clip(m_i + s_i, 0.0, 100.0), color="#1f77b4", alpha=0.18)
        ax2.plot(d_grid, m_s, marker="^", markersize=4.5, linewidth=1.8, color="#d62728",
                 label=f"$s \\leq t_c$ @ R≈0.3 (Acc@20m={m_s[idx20]:.1f}%±{s_s[idx20]:.1f}%)")
        ax2.fill_between(d_grid, np.clip(m_s - s_s, 0.0, 100.0), np.clip(m_s + s_s, 0.0, 100.0), color="#d62728", alpha=0.14)
        ax2.plot(d_grid, succ_all_m, marker="s", markersize=4.0, linewidth=1.5, linestyle="--", color="#2ca02c",
                 label=f"All localized ($n_{{\\mathrm{{inliers}}}}\\geq 3$, {100*agg['success_20m_mean']:.1f}%)")
        ax2.axvline(20.0, color="#444444", linestyle="--", linewidth=1.1, label="20 m threshold")
        ax2.set_xlabel("Position error threshold $d$ (m)")
        ax2.set_ylabel("Accepted localization success (%)")
        ax2.set_ylim(0.0, 105.0)
        ax2.set_title("Success vs. Distance at $R \\approx 0.3$ Operating Point")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(loc="best", fontsize=8.0)
    else:
        rec_m = np.asarray(agg["recall_mean"], dtype=np.float64)
        prec_m = np.asarray(agg["precision_mean"], dtype=np.float64)
        prec_s = np.asarray(agg["precision_std"], dtype=np.float64)
        succ_m = 100.0 * np.asarray(agg["success_mean"], dtype=np.float64)
        succ_s = 100.0 * np.asarray(agg["success_std"], dtype=np.float64)

        ax1.plot(rec_m, prec_m, marker="o", markersize=4.5, linewidth=2.0, color="#1f77b4", label="Stage A (5-seed mean)")
        ax1.fill_between(rec_m, np.clip(prec_m - prec_s, 0.0, 1.0), np.clip(prec_m + prec_s, 0.0, 1.0), color="#1f77b4", alpha=0.2, label="±1 std")
        ax1.set_xlabel("Recall")
        ax1.set_ylabel("Precision")
        ax1.set_xlim(-0.02, 1.02)
        ax1.set_ylim(-0.02, 1.05)
        ax1.set_title(f"Precision-Recall ($t_L={t_L:.0f}$ m, stride={agg['stride']})")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="best", fontsize=8.5)

        ax2.plot(d_grid, succ_m, marker="s", markersize=4.5, linewidth=2.0, color="#2ca02c", label="Stage A (5-seed mean)")
        ax2.fill_between(d_grid, np.clip(succ_m - succ_s, 0.0, 100.0), np.clip(succ_m + succ_s, 0.0, 100.0), color="#2ca02c", alpha=0.2, label="±1 std")
        ax2.axvline(20.0, color="#d62728", linestyle="--", linewidth=1.2, label="20 m threshold")
        ax2.set_xlabel("Position error threshold $d$ (m)")
        ax2.set_ylabel("Localisation success (%)")
        ax2.set_ylim(0.0, 105.0)
        ax2.set_title(f"Success Curve (Succ@20m = {100*agg['success_20m_mean']:.1f}% ± {100*agg['success_20m_std']:.1f}%)")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(loc="best", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    """Build all available Phase 5 figures in ``reports/``."""
    parser = argparse.ArgumentParser(description="Generate Phase 5 X-View figures")
    parser.add_argument("--reports", type=str, default=str(Path(__file__).resolve().parent.parent.parent / "reports"))
    args = parser.parse_args()
    rdir = Path(args.reports)

    summary_yaml = rdir / "full_summary_seeds0_4.yaml"
    if summary_yaml.is_file():
        plot_main_pr_and_success(summary_yaml, rdir / "fig_main_pr_success.png")

    ablations = [
        ("ablation_6a_nm.csv", "Fig. 6a: Descriptor Size $(n, m)$ Ablation", "fig6a_descriptor_nm.png"),
        ("ablation_6b_query_len.csv", "Fig. 6b: Query Window Length Ablation", "fig6b_query_length.png"),
        ("ablation_6c_merge_dist.csv", "Fig. 6c: Vertex Merge Distance Ablation", "fig6c_merge_dist.png"),
        ("ablation_6e_classes.csv", "Fig. 6e: Semantic Class Subset Ablation", "fig6e_class_groups.png"),
    ]
    for csv_name, title, fig_name in ablations:
        csv_p = rdir / csv_name
        if csv_p.is_file():
            plot_pr_ablation(csv_p, title, rdir / fig_name)


if __name__ == "__main__":
    main()
