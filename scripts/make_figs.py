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
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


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


def plot_main_pr_and_success(summary_yaml: Path, out_path: Path) -> None:
    """Plot 5-seed mean ± 1 std PR curve and Success vs. distance curve."""
    with open(summary_yaml, "r") as fh:
        agg = yaml.safe_load(fh)

    rec_m = np.asarray(agg["recall_mean"], dtype=np.float64)
    prec_m = np.asarray(agg["precision_mean"], dtype=np.float64)
    prec_s = np.asarray(agg["precision_std"], dtype=np.float64)

    d_grid = np.asarray(agg["success_grid_m"], dtype=np.float64)
    succ_m = 100.0 * np.asarray(agg["success_mean"], dtype=np.float64)
    succ_s = 100.0 * np.asarray(agg["success_std"], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: PR curve
    ax1.plot(rec_m, prec_m, marker="o", markersize=4.5, linewidth=2.0, color="#1f77b4", label="Stage A (5-seed mean)")
    ax1.fill_between(
        rec_m,
        np.clip(prec_m - prec_s, 0.0, 1.0),
        np.clip(prec_m + prec_s, 0.0, 1.0),
        color="#1f77b4",
        alpha=0.2,
        label="±1 std",
    )
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_title(f"Precision-Recall ($t_L={agg['t_L_m']:.0f}$ m, stride={agg['stride']})")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=8.5)

    # Right: Success curve
    ax2.plot(d_grid, succ_m, marker="s", markersize=4.5, linewidth=2.0, color="#2ca02c", label="Stage A (5-seed mean)")
    ax2.fill_between(
        d_grid,
        np.clip(succ_m - succ_s, 0.0, 100.0),
        np.clip(succ_m + succ_s, 0.0, 100.0),
        color="#2ca02c",
        alpha=0.2,
        label="±1 std",
    )
    ax2.axvline(20.0, color="#d62728", linestyle="--", linewidth=1.2, label="20 m threshold")
    ax2.set_xlabel("Position error threshold $d$ (m)")
    ax2.set_ylabel("Localisation success (%)")
    ax2.set_ylim(0.0, 105.0)
    ax2.set_title(
        f"Success Curve (Succ@20m = {100*agg['success_20m_mean']:.1f}% ± {100*agg['success_20m_std']:.1f}%)"
    )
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
    parser.add_argument("--reports", type=str, default=str(Path(__file__).resolve().parent.parent / "reports"))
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
