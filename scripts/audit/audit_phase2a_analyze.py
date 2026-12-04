#!/usr/bin/env python
"""Analyze Phase 2A collected data and generate all Q1, Q2, and Q3 CSVs & figures.

Reads ONLY the outputs of ``scripts/audit_q1e_gt_check.py`` and
``scripts/audit_phase2a_collect.py`` (never alters pipeline code or
``configs/default.yaml``) and writes verified tables + plots into:
  * ``reports/audit/q1/``
  * ``reports/audit/q2/``
  * ``reports/audit/q3/``
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.metrics import pr_curve_inliers, precision_at_recall  # noqa: E402


LOC_THRESH_M = 20.0
BOOTSTRAP_BLOCK_STRIDE1 = 30
BOOTSTRAP_BLOCK_STRIDE2 = 15  # 15 stride-2 windows ~= 30 frames
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 2026


# =====================================================================
# Shared helpers
# =====================================================================

def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _block_bootstrap_indices(n: int, block_len: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / float(block_len)))
    starts = rng.integers(0, n, size=(n_resamples, n_blocks))
    offsets = np.arange(block_len, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    return idx.reshape(n_resamples, n_blocks * block_len)[:, :n]


def _bootstrap_ci_seed_mean(
    per_seed_vals: list[np.ndarray],
    fn: Callable[[np.ndarray], float],
    block_len: int,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Synchronized circular block bootstrap across seeds assuming aligned windows."""
    n = len(per_seed_vals[0])
    idx_mat = _block_bootstrap_indices(n, block_len, n_resamples, rng)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = idx_mat[b]
        vals = [fn(arr[idx]) for arr in per_seed_vals]
        boot_means[b] = float(np.nanmean(vals))
    lo, hi = np.nanpercentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def _auroc_binary(pos_mask: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUROC where higher score = predicted positive. Invalid/nonfinite gets worst rank."""
    valid = np.isfinite(score)
    clean_s = np.where(valid, score, -np.inf)
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(pos_mask) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks for ties using argsort + unique groups
    order = np.argsort(clean_s, kind="mergesort")
    sorted_s = clean_s[order]
    ranks = np.empty(len(clean_s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _pr_curve_general(
    errors: np.ndarray,
    finite_gate: np.ndarray,
    score: np.ndarray,
    higher_is_better: bool,
    recall_over_correct: bool = True,
    t_L: float = LOC_THRESH_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep all unique finite scores strict->loose; higher score means higher confidence if higher_is_better."""
    pos = errors <= t_L
    denom = int(pos.sum()) if recall_over_correct else int(len(errors))
    valid = finite_gate & np.isfinite(score)
    uniq = np.unique(score[valid])
    thresholds = np.sort(uniq)[::-1] if higher_is_better else np.sort(uniq)

    prec = np.empty(len(thresholds), dtype=np.float64)
    rec = np.empty(len(thresholds), dtype=np.float64)
    for k, th in enumerate(thresholds):
        acc = valid & (score >= th) if higher_is_better else valid & (score <= th)
        n_acc = int(acc.sum())
        tp = int((acc & pos).sum())
        prec[k] = (tp / float(n_acc)) if n_acc > 0 else 1.0
        rec[k] = (tp / float(denom)) if denom > 0 else 0.0
    return prec, rec, thresholds


def _pr_auc(prec: np.ndarray, rec: np.ndarray) -> float:
    if len(rec) == 0:
        return 0.0
    if rec[0] > 0.0:
        r_i = np.concatenate([[0.0], rec])
        p_i = np.concatenate([[prec[0]], prec])
    else:
        r_i = rec
        p_i = prec
    return float(np.trapezoid(p_i, r_i))


def _envelope(prec: np.ndarray, rec: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = np.full(len(grid), np.nan, dtype=np.float64)
    for idx, rt in enumerate(grid):
        m = rec >= rt
        if np.any(m):
            out[idx] = float(np.max(prec[m]))
    return out


# =====================================================================
# Load 5-seed data
# =====================================================================

def load_5_seeds(q3_dir: Path) -> list[dict[str, np.ndarray]]:
    seeds_data = []
    for s in range(5):
        rows = _load_csv_rows(q3_dir / f"per_query_seed_{s}.csv")
        d = {
            "j": np.array([int(r["j"]) for r in rows], dtype=np.int64),
            "n_q_vertices": np.array([int(r["n_q_vertices"]) for r in rows], dtype=np.int64),
            "n_q_edges": np.array([int(r["n_q_edges"]) for r in rows], dtype=np.int64),
            "n_matches": np.array([int(r["n_matches"]) for r in rows], dtype=np.int64),
            "n_inliers": np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64),
            "s": np.array([float(r["s"]) for r in rows], dtype=np.float64),
            "rms_inliers_ransac": np.array([float(r["rms_inliers_ransac"]) for r in rows], dtype=np.float64),
            "rms_all_matches": np.array([float(r["rms_all_matches"]) for r in rows], dtype=np.float64),
            "mean_inlier_dist": np.array([float(r["mean_inlier_dist"]) for r in rows], dtype=np.float64),
            "inlier_ratio": np.array([float(r["inlier_ratio"]) for r in rows], dtype=np.float64),
            "error_m": np.array([float(r["error_m"]) for r in rows], dtype=np.float64),
            "n_gt_consistent_5m": np.array([int(r["n_gt_consistent_5m"]) for r in rows], dtype=np.int64),
            "n_gt_consistent_10m": np.array([int(r["n_gt_consistent_10m"]) for r in rows], dtype=np.int64),
            "n_gt_consistent_20m": np.array([int(r["n_gt_consistent_20m"]) for r in rows], dtype=np.int64),
            "frac_gt_consistent_5m": np.array([float(r["frac_gt_consistent_5m"]) for r in rows], dtype=np.float64),
            "frac_gt_consistent_20m": np.array([float(r["frac_gt_consistent_20m"]) for r in rows], dtype=np.float64),
            "gt_match_offset_median_m": np.array([float(r["gt_match_offset_median_m"]) for r in rows], dtype=np.float64),
            "gt_match_offset_p90_m": np.array([float(r["gt_match_offset_p90_m"]) for r in rows], dtype=np.float64),
        }
        seeds_data.append(d)
    return seeds_data


# =====================================================================
# Q1 Analysis
# =====================================================================

def analyze_q1(
    seeds: list[dict[str, np.ndarray]],
    tables_dir: Path,
    figs_dir: Path,
    npz_dir: Path,
    rng: np.random.Generator,
) -> None:
    n_win = len(seeds[0]["j"])
    idx_boot = _block_bootstrap_indices(n_win, BOOTSTRAP_BLOCK_STRIDE1, BOOTSTRAP_RESAMPLES, rng)

    # --- Q1a: Operating-point table (Recall 0.05..1.0 under BOTH definitions) ---
    targets = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    q1a_rows: list[dict[str, Any]] = []

    score_configs = [
        ("n_inliers (>= tau)", lambda d: d["n_inliers"].astype(np.float64), True),
        ("s (RMS_inliers <= t_c)", lambda d: d["s"], False),
    ]
    recall_defs = [
        ("over_correct (TP / P_total)", True),
        ("over_all (TP / N_all)", False),
    ]

    for s_label, s_fn, higher_b in score_configs:
        for r_label, rec_correct in recall_defs:
            for r_targ in targets:
                th_l, prec_l, acc_l, rec_c_l, rec_a_l = [], [], [], [], []
                seed_chosen_th = []
                for d in seeds:
                    err = d["error_m"]
                    gate = np.isfinite(d["s"])
                    sc = s_fn(d)
                    p_arr, rc_arr, th_arr = _pr_curve_general(
                        err, gate, sc, higher_b, recall_over_correct=rec_correct
                    )
                    mask_ok = rc_arr >= r_targ - 1e-12
                    if not np.any(mask_ok):
                        seed_chosen_th.append(None)
                        continue
                    # First point reaching >= r_targ (strictest threshold reaching target)
                    k_op = int(np.where(mask_ok)[0][0])
                    th_star = float(th_arr[k_op])
                    seed_chosen_th.append(th_star)
                    acc_mask = gate & (sc >= th_star if higher_b else sc <= th_star)
                    pos = err <= LOC_THRESH_M
                    tp = int((acc_mask & pos).sum())
                    n_acc = int(acc_mask.sum())
                    th_l.append(th_star)
                    prec_l.append((tp / float(n_acc)) if n_acc > 0 else 1.0)
                    acc_l.append(n_acc / float(len(err)))
                    rec_c_l.append(tp / float(pos.sum()))
                    rec_a_l.append(tp / float(len(err)))

                n_valid = len(prec_l)
                if n_valid == 5:
                    # Block-bootstrap CI at those fixed operating thresholds
                    b_prec = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
                    b_acc = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
                    for b in range(BOOTSTRAP_RESAMPLES):
                        bi = idx_boot[b]
                        ps, acs = [], []
                        for si, d in enumerate(seeds):
                            th_s = seed_chosen_th[si]
                            err_b = d["error_m"][bi]
                            sc_b = s_fn(d)[bi]
                            gate_b = np.isfinite(d["s"][bi])
                            am = gate_b & (sc_b >= th_s if higher_b else sc_b <= th_s)
                            tp_b = int((am & (err_b <= LOC_THRESH_M)).sum())
                            na_b = int(am.sum())
                            ps.append((tp_b / float(na_b)) if na_b > 0 else 1.0)
                            acs.append(na_b / float(len(err_b)))
                        b_prec[b] = np.mean(ps)
                        b_acc[b] = np.mean(acs)
                    p_ci_lo, p_ci_hi = [float(v) for v in np.percentile(b_prec, [2.5, 97.5])]
                    a_ci_lo, a_ci_hi = [float(v) for v in np.percentile(b_acc, [2.5, 97.5])]
                else:
                    p_ci_lo = p_ci_hi = a_ci_lo = a_ci_hi = float("nan")

                q1a_rows.append(
                    {
                        "score_variant": s_label,
                        "recall_definition": r_label,
                        "target_recall": r_targ,
                        "valid_seeds": n_valid,
                        "threshold_mean": float(np.mean(th_l)) if th_l else float("nan"),
                        "precision_mean": float(np.mean(prec_l)) if prec_l else float("nan"),
                        "precision_std": float(np.std(prec_l)) if prec_l else float("nan"),
                        "precision_ci95_lo": p_ci_lo,
                        "precision_ci95_hi": p_ci_hi,
                        "accepted_frac_all_mean": float(np.mean(acc_l)) if acc_l else float("nan"),
                        "accepted_frac_all_std": float(np.std(acc_l)) if acc_l else float("nan"),
                        "accepted_frac_ci95_lo": a_ci_lo,
                        "accepted_frac_ci95_hi": a_ci_hi,
                        "acc_among_accepted_mean": float(np.mean(prec_l)) if prec_l else float("nan"),
                        "recall_over_correct_mean": float(np.mean(rec_c_l)) if rec_c_l else float("nan"),
                        "recall_over_all_mean": float(np.mean(rec_a_l)) if rec_a_l else float("nan"),
                    }
                )
    _write_csv(tables_dir / "q1a_operating_points.csv", q1a_rows)

    # --- Q1b: Graph size vs localization success ---
    bins = [
        ("<20", 0, 19),
        ("20-40 (Paper)", 20, 40),
        ("41-60", 41, 60),
        ("61-80", 61, 80),
        ("81-100", 81, 100),
        (">100", 101, 10**6),
    ]
    v_counts = seeds[0]["n_q_vertices"]
    q1b_rows: list[dict[str, Any]] = []
    for b_lbl, lo_v, hi_v in bins:
        b_mask = (v_counts >= lo_v) & (v_counts <= hi_v)
        n_b = int(b_mask.sum())
        accs = [float(np.mean(d["error_m"][b_mask] <= LOC_THRESH_M)) for d in seeds]
        med_errs = [float(np.median(d["error_m"][b_mask])) for d in seeds]
        inls = [float(np.mean(d["n_inliers"][b_mask])) for d in seeds]
        gt_fr = [float(np.mean(d["frac_gt_consistent_5m"][b_mask])) for d in seeds]

        # Block bootstrap within bin (contiguous block resample on full index then filter b_mask)
        b_ci_vals = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
        for b in range(BOOTSTRAP_RESAMPLES):
            bi = idx_boot[b]
            m_b = b_mask[bi]
            if np.any(m_b):
                b_ci_vals[b] = float(np.mean([np.mean(d["error_m"][bi][m_b] <= LOC_THRESH_M) for d in seeds]))
            else:
                b_ci_vals[b] = float("nan")
        ci_lo, ci_hi = [float(v) for v in np.nanpercentile(b_ci_vals, [2.5, 97.5])]

        q1b_rows.append(
            {
                "vertex_bin": b_lbl,
                "n_windows": n_b,
                "window_fraction": n_b / float(n_win),
                "acc20_mean": float(np.mean(accs)),
                "acc20_std": float(np.std(accs)),
                "acc20_ci95_lo": ci_lo,
                "acc20_ci95_hi": ci_hi,
                "median_error_m_mean": float(np.mean(med_errs)),
                "mean_n_inliers_mean": float(np.mean(inls)),
                "mean_frac_gt_5m_mean": float(np.mean(gt_fr)),
            }
        )
    _write_csv(tables_dir / "q1b_graph_size_bins.csv", q1b_rows)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    xs = np.arange(len(q1b_rows))
    vals = [100.0 * r["acc20_mean"] for r in q1b_rows]
    errs = [100.0 * r["acc20_std"] for r in q1b_rows]
    colors = ["#2ca02c" if "Paper" in r["vertex_bin"] else "#1f77b4" for r in q1b_rows]
    ax.bar(xs, vals, yerr=errs, capsize=4, color=colors, alpha=0.88)
    for i, r in enumerate(q1b_rows):
        ax.text(i, vals[i] + errs[i] + 0.8, f"n={r['n_windows']}\n({100*r['window_fraction']:.1f}%)",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["vertex_bin"] for r in q1b_rows])
    ax.set_ylabel("Unfiltered Acc@20m (%, 5-seed mean ± std)")
    ax.set_xlabel("Query Submap Vertex Count $V$")
    ax.set_title("Q1b: Localization Accuracy vs. Query Graph Size (Paper Range Highlighted)")
    ax.set_ylim(0, max(vals) + 10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    figs_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(figs_dir / "q1b_graph_size_vs_acc.png"), dpi=150)
    plt.close(fig)

    # --- Q1c: Vertex 3D position offsets under GT (optional if intermediate .npz dumps exist) ---
    npz_paths = [npz_dir / f"vertex_offsets_seed_{s}.npz" for s in range(5)]
    if all(p.is_file() for p in npz_paths):
        q1c_rows: list[dict[str, Any]] = []
        nn_arrs, match_arrs, inl_arrs = [], [], []
        for npz_p in npz_paths:
            npz = np.load(npz_p)
            nn_arrs.append(npz["nn_same_cls_dists"].astype(np.float64))
            match_arrs.append(npz["matched_pair_dists"].astype(np.float64))
            inl_arrs.append(npz["inlier_pair_dists"].astype(np.float64))

        def _summarize_offsets(label: str, arr_list: list[np.ndarray]) -> dict[str, Any]:
            meds = [float(np.median(a)) for a in arr_list]
            p90s = [float(np.percentile(a, 90)) for a in arr_list]
            means = [float(np.mean(a)) for a in arr_list]
            le20 = [float(np.mean(a <= 20.0)) for a in arr_list]
            gt20 = [float(np.mean(a > 20.0)) for a in arr_list]
            le5 = [float(np.mean(a <= 5.0)) for a in arr_list]
            return {
                "category": label,
                "count_per_seed_mean": float(np.mean([len(a) for a in arr_list])),
                "median_m_mean": float(np.mean(meds)),
                "median_m_std": float(np.std(meds)),
                "p90_m_mean": float(np.mean(p90s)),
                "p90_m_std": float(np.std(p90s)),
                "mean_m_mean": float(np.mean(means)),
                "frac_le_5m_mean": float(np.mean(le5)),
                "frac_le_20m_mean": float(np.mean(le20)),
                "frac_gt_20m_mean": float(np.mean(gt20)),
            }

        q1c_rows.append(_summarize_offsets("nearest_same_class_Gdb_vertex (per G_q vertex)", nn_arrs))
        q1c_rows.append(_summarize_offsets("all_top_k_descriptor_matches (k=5)", match_arrs))
        q1c_rows.append(_summarize_offsets("corridor_matches_within_20m (true region)", [a[a <= 20.0] for a in match_arrs]))
        q1c_rows.append(_summarize_offsets("ransac_consensus_inliers", inl_arrs))
        _write_csv(tables_dir / "q1c_vertex_position_error.csv", q1c_rows)

        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        bins_off = np.linspace(0.0, 60.0, 45)
        ax.hist(np.clip(nn_arrs[0], 0, 60), bins=bins_off, density=True, alpha=0.55, color="#2ca02c",
                label=f"Nearest same-class $G_{{db}}$ vertex (med={np.median(nn_arrs[0]):.2f}m, p90={np.percentile(nn_arrs[0], 90):.2f}m)")
        ax.hist(np.clip(match_arrs[0], 0, 60), bins=bins_off, density=True, alpha=0.45, color="#d62728",
                label=f"Top-5 descriptor matches (med={np.median(match_arrs[0]):.2f}m, clipped at 60m)")
        ax.axvline(20.0, color="#111111", linestyle="--", linewidth=1.4, label="2 × merge_dist = 20 m")
        ax.set_xlabel("3D Vertex Position Offset Under GT Alignment (m)")
        ax.set_ylabel("Density")
        ax.set_title("Q1c: G_q vs G_db Vertex Position Offsets (Seed 0 Distribution)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        npz_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(npz_dir / "q1c_vertex_offset_hist.png"), dpi=150)
        plt.close(fig)
    else:
        print(f"[Q1c] Skipping vertex_offsets_seed_*.npz analysis (not found in {npz_dir}; run audit_phase2a_collect.py to regenerate)")

    # --- Q1d: Aliasing diagnostics ---
    aliasing_metrics = [
        ("frac_gt_consistent_5m", lambda d: d["frac_gt_consistent_5m"]),
        ("frac_gt_consistent_20m", lambda d: d["frac_gt_consistent_20m"]),
        ("zero_gt_consistent_5m_frac", lambda d: (d["n_gt_consistent_5m"] == 0).astype(np.float64)),
        ("zero_gt_consistent_10m_frac", lambda d: (d["n_gt_consistent_10m"] == 0).astype(np.float64)),
        ("zero_gt_consistent_20m_frac", lambda d: (d["n_gt_consistent_20m"] == 0).astype(np.float64)),
        ("lt3_gt_consistent_5m_frac", lambda d: (d["n_gt_consistent_5m"] < 3).astype(np.float64)),
        ("lt3_gt_consistent_20m_frac", lambda d: (d["n_gt_consistent_20m"] < 3).astype(np.float64)),
        ("mean_n_matches", lambda d: d["n_matches"].astype(np.float64)),
        ("mean_n_gt_consistent_5m", lambda d: d["n_gt_consistent_5m"].astype(np.float64)),
    ]
    q1d_rows: list[dict[str, Any]] = []
    for m_name, fn in aliasing_metrics:
        arr_l = [fn(d) for d in seeds]
        means = [float(np.mean(a)) for a in arr_l]
        ci_lo, ci_hi = _bootstrap_ci_seed_mean(arr_l, lambda x: float(np.mean(x)), BOOTSTRAP_BLOCK_STRIDE1, BOOTSTRAP_RESAMPLES, rng)
        q1d_rows.append(
            {
                "metric": m_name,
                "mean": float(np.mean(means)),
                "std": float(np.std(means)),
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
            }
        )
    _write_csv(tables_dir / "q1d_aliasing.csv", q1d_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    all_frac5 = np.concatenate([d["frac_gt_consistent_5m"] for d in seeds])
    all_cnt5 = np.concatenate([d["n_gt_consistent_5m"] for d in seeds])
    ax1.hist(all_frac5, bins=25, color="#1f77b4", edgecolor="white", alpha=0.85)
    ax1.set_xlabel("Fraction of Top-5 Matches Within 5 m of GT")
    ax1.set_ylabel("Query Windows (5 seeds pooled)")
    ax1.set_title(f"Q1d: True-Match Fraction (Mean={100*all_frac5.mean():.2f}%)")
    ax1.grid(True, linestyle=":", alpha=0.5)

    bins_c = np.arange(0, min(int(all_cnt5.max()) + 2, 35), 1)
    ax2.hist(all_cnt5, bins=bins_c, color="#d62728", edgecolor="white", alpha=0.85)
    ax2.axvline(3.0, color="#111111", linestyle="--", linewidth=1.3, label="Min 3 for RANSAC")
    ax2.set_xlabel("Count of GT-Consistent Matches (<= 5 m) per Query")
    ax2.set_ylabel("Query Windows (5 seeds pooled)")
    ax2.set_title(f"Q1d: Zero-Inlier Queries = {100*np.mean(all_cnt5 == 0):.1f}%, <3 = {100*np.mean(all_cnt5 < 3):.1f}%")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(str(figs_dir / "q1d_aliasing_hist.png"), dpi=150)
    plt.close(fig)


# =====================================================================
# Q2 Analysis
# =====================================================================

def analyze_q2(
    seeds: list[dict[str, np.ndarray]],
    per_query_dir: Path,
    tables_dir: Path,
    figs_dir: Path,
    rng: np.random.Generator,
) -> None:
    # --- Q2a: PR curves ---
    r_grid = np.linspace(0.0, 1.0, 201)
    configs = [
        ("s <= t_c (RMS_inliers)", lambda d: d["s"], False, True, "Recall = TP / (TP + FN) [correct]"),
        ("s <= t_c (RMS_inliers)", lambda d: d["s"], False, False, "Recall = TP / N_all [all]"),
        ("n_inliers >= tau", lambda d: d["n_inliers"].astype(np.float64), True, True, "Recall = TP / (TP + FN) [correct]"),
        ("n_inliers >= tau", lambda d: d["n_inliers"].astype(np.float64), True, False, "Recall = TP / N_all [all]"),
    ]
    pr_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    palette = ["#d62728", "#ff9896", "#1f77b4", "#aec7e8"]
    styles = ["-", "--", "-", "--"]

    for i_c, (name, sc_fn, hb, rec_pos, rec_lbl) in enumerate(configs):
        envs, aucs, p02s, p03s, p04s, p05s = [], [], [], [], [], []
        for d in seeds:
            p, r, _ = _pr_curve_general(d["error_m"], np.isfinite(d["s"]), sc_fn(d), hb, recall_over_correct=rec_pos)
            envs.append(_envelope(p, r, r_grid))
            aucs.append(_pr_auc(p, r))
            lvls = precision_at_recall(p, r, [0.2, 0.3, 0.4, 0.5])
            p02s.append(float(lvls[0]))
            p03s.append(float(lvls[1]))
            p04s.append(float(lvls[2]))
            p05s.append(float(lvls[3]))

        mat = np.vstack(envs)
        valid = np.all(np.isfinite(mat), axis=0)
        mean_p = np.mean(mat[:, valid], axis=0)
        std_p = np.std(mat[:, valid], axis=0)
        rx = r_grid[valid]
        for r_v, mp, sp in zip(rx, mean_p, std_p):
            pr_rows.append(
                {
                    "score_variant": name,
                    "recall_definition": rec_lbl,
                    "recall": float(r_v),
                    "precision_mean": float(mp),
                    "precision_std": float(sp),
                }
            )
        ax.plot(rx, mean_p, color=palette[i_c], linestyle=styles[i_c], linewidth=2.0,
                label=f"{name} | {rec_lbl} (AUC={np.mean(aucs):.3f})")
        ax.fill_between(rx, np.clip(mean_p - std_p, 0, 1), np.clip(mean_p + std_p, 0, 1),
                        color=palette[i_c], alpha=0.14)

        def _fmt_nan(vlist: list[float]) -> tuple[float, float]:
            arr = np.asarray(vlist, dtype=np.float64)
            return (float(np.mean(arr)), float(np.std(arr))) if np.all(np.isfinite(arr)) else (float("nan"), float("nan"))

        comp_rows.append(
            {
                "metric_group": f"{name} | {rec_lbl}",
                "pr_auc_mean": float(np.mean(aucs)),
                "pr_auc_std": float(np.std(aucs)),
                "p_at_r02_mean": _fmt_nan(p02s)[0],
                "p_at_r02_std": _fmt_nan(p02s)[1],
                "p_at_r03_mean": _fmt_nan(p03s)[0],
                "p_at_r03_std": _fmt_nan(p03s)[1],
                "p_at_r04_mean": _fmt_nan(p04s)[0],
                "p_at_r04_std": _fmt_nan(p04s)[1],
                "p_at_r05_mean": _fmt_nan(p05s)[0],
                "p_at_r05_std": _fmt_nan(p05s)[1],
                "paper_value": "not provided (curves in Fig. 6/7 lack printed numeric PR coordinates; operating point=85% within 20m)",
            }
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Q2a: Precision-Recall Curves (Paper Axes Style, t_L = 20 m, 5-Seed Mean ± Std)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(str(figs_dir / "q2a_pr_curves.png"), dpi=150)
    plt.close(fig)

    _write_csv(tables_dir / "q2a_pr_curves.csv", pr_rows)
    _write_csv(tables_dir / "q2a_paper_comparison.csv", comp_rows)

    # --- Q2b: Ablations 6a, 6b, 6c, 6e ---
    ab_specs = [
        ("6a", "6a: Descriptor (n, m)", "n=200 and m in 3-5 best"),
        ("6b", "6b: Query length (L)", "larger query graph is better"),
        ("6c", "6c: Merge distance", "10 m best"),
        ("6e", "6e: Class groups", "inconclusive"),
    ]
    missing = [tag for tag, _, _ in ab_specs if not (per_query_dir / f"ablation_{tag}_per_query.csv").is_file()]
    if missing:
        print(f"Skipping Q2b for now; waiting on ablations: {missing}")
        return
    ab_sum_rows: list[dict[str, Any]] = []
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0))

    for idx_ab, (tag, title, paper_stmt) in enumerate(ab_specs):
        ax = axes[idx_ab // 2, idx_ab % 2]
        raw = _load_csv_rows(per_query_dir / f"ablation_{tag}_per_query.csv")
        settings: list[str] = []
        grouped: dict[str, list[dict[str, str]]] = {}
        for r in raw:
            st = r["setting"]
            if st not in grouped:
                grouped[st] = []
                settings.append(st)
            grouped[st].append(r)

        colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
        for i_s, st in enumerate(settings):
            srows = grouped[st]
            err = np.array([float(x["error_m"]) for x in srows], dtype=np.float64)
            sv = np.array([float(x["s"]) for x in srows], dtype=np.float64)
            inl = np.array([int(x["n_inliers"]) for x in srows], dtype=np.int64)
            gate = np.isfinite(sv)
            pos = err <= LOC_THRESH_M

            # Bootstrap CI for Acc@20m (block_len=15 stride-2 windows ~= 30 frames)
            bi = _block_bootstrap_indices(len(err), BOOTSTRAP_BLOCK_STRIDE2, BOOTSTRAP_RESAMPLES, rng)
            acc20_ci_lo, acc20_ci_hi = [float(v) for v in np.percentile(np.mean(pos[bi], axis=1), [2.5, 97.5])]

            p_s_c, r_s_c, _ = _pr_curve_general(err, gate, sv, False, recall_over_correct=True)
            p_s_a, r_s_a, _ = _pr_curve_general(err, gate, sv, False, recall_over_correct=False)
            p_i_c, r_i_c, _ = _pr_curve_general(err, gate, inl.astype(np.float64), True, recall_over_correct=True)

            s_lvls_a = precision_at_recall(p_s_a, r_s_a, [0.2])
            s_lvls_c = precision_at_recall(p_s_c, r_s_c, [0.2, 0.3])
            i_lvls_c = precision_at_recall(p_i_c, r_i_c, [0.2, 0.3])

            ab_sum_rows.append(
                {
                    "ablation": tag,
                    "setting": st,
                    "n_queries": len(err),
                    "db_vertices": int(srows[0]["db_vertices"]),
                    "acc20_all": float(np.mean(pos)),
                    "acc20_ci95_lo": acc20_ci_lo,
                    "acc20_ci95_hi": acc20_ci_hi,
                    "s_pr_auc_correct": _pr_auc(p_s_c, r_s_c),
                    "s_pr_auc_all": _pr_auc(p_s_a, r_s_a),
                    "s_p_at_r02_all": float(s_lvls_a[0]),
                    "s_p_at_r02_correct": float(s_lvls_c[0]),
                    "inlier_pr_auc_correct": _pr_auc(p_i_c, r_i_c),
                    "inlier_p_at_r02_correct": float(i_lvls_c[0]),
                    "inlier_p_at_r03_correct": float(i_lvls_c[1]),
                    "paper_stated_trend": paper_stmt,
                }
            )
            c = colors[i_s % len(colors)]
            ax.plot(r_i_c, p_i_c, color=c, linewidth=1.8, linestyle="-",
                    label=f"{st} [inliers] (AUC={_pr_auc(p_i_c, r_i_c):.3f}, Acc={100*np.mean(pos):.1f}%)")
            ax.plot(r_s_c, p_s_c, color=c, linewidth=1.2, linestyle="--", alpha=0.6)

        ax.set_title(f"{title} (paper: {paper_stmt})")
        ax.set_xlabel("Recall = TP / (TP + FN) [dashed = s <= t_c]")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="best", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(str(figs_dir / "q2b_ablations.png"), dpi=150)
    plt.close(fig)
    _write_csv(tables_dir / "q2b_ablation_summary.csv", ab_sum_rows)


# =====================================================================
# Q3 Analysis
# =====================================================================

def analyze_q3(
    seeds: list[dict[str, np.ndarray]],
    tables_dir: Path,
    figs_dir: Path,
    rng: np.random.Generator,
) -> None:
    # --- Q3b: Score distributions, AUROC, PR-AUC ---
    score_defs = [
        ("n_inliers", lambda d: np.where(np.isfinite(d["s"]), d["n_inliers"].astype(np.float64), -np.inf)),
        ("inlier_ratio", lambda d: np.where(np.isfinite(d["s"]), d["inlier_ratio"], -np.inf)),
        ("-s (-rms_inliers)", lambda d: -d["s"]),
        ("-mean_inlier_dist", lambda d: -d["mean_inlier_dist"]),
        ("-rms_all_matches", lambda d: -d["rms_all_matches"]),
    ]

    q3b_rows: list[dict[str, Any]] = []
    for name, fn in score_defs:
        aurocs, pr_aucs_c, pr_aucs_a, p02s, p03s = [], [], [], [], []
        for d in seeds:
            pos = d["error_m"] <= LOC_THRESH_M
            sc = fn(d)
            aurocs.append(_auroc_binary(pos, sc))
            pc, rc, _ = _pr_curve_general(d["error_m"], np.isfinite(d["s"]), sc, True, recall_over_correct=True)
            pa, ra, _ = _pr_curve_general(d["error_m"], np.isfinite(d["s"]), sc, True, recall_over_correct=False)
            pr_aucs_c.append(_pr_auc(pc, rc))
            pr_aucs_a.append(_pr_auc(pa, ra))
            lv = precision_at_recall(pc, rc, [0.2, 0.3])
            p02s.append(float(lv[0]))
            p03s.append(float(lv[1]))

        # Block bootstrap CI for AUROC and PR-AUC (over_correct)
        err_l = [d["error_m"] for d in seeds]
        sc_l = [fn(d) for d in seeds]
        gate_l = [np.isfinite(d["s"]) for d in seeds]
        n_w = len(err_l[0])
        bi_mat = _block_bootstrap_indices(n_w, BOOTSTRAP_BLOCK_STRIDE1, BOOTSTRAP_RESAMPLES, rng)
        b_aur, b_pra = np.empty(BOOTSTRAP_RESAMPLES), np.empty(BOOTSTRAP_RESAMPLES)
        for b in range(BOOTSTRAP_RESAMPLES):
            bi = bi_mat[b]
            aur_s, pra_s = [], []
            for si in range(5):
                aur_s.append(_auroc_binary(err_l[si][bi] <= LOC_THRESH_M, sc_l[si][bi]))
                pc_b, rc_b, _ = _pr_curve_general(err_l[si][bi], gate_l[si][bi], sc_l[si][bi], True, recall_over_correct=True)
                pra_s.append(_pr_auc(pc_b, rc_b))
            b_aur[b] = float(np.nanmean(aur_s))
            b_pra[b] = float(np.nanmean(pra_s))

        q3b_rows.append(
            {
                "score": name,
                "auroc_mean": float(np.mean(aurocs)),
                "auroc_std": float(np.std(aurocs)),
                "auroc_ci95_lo": float(np.nanpercentile(b_aur, 2.5)),
                "auroc_ci95_hi": float(np.nanpercentile(b_aur, 97.5)),
                "pr_auc_correct_mean": float(np.mean(pr_aucs_c)),
                "pr_auc_correct_std": float(np.std(pr_aucs_c)),
                "pr_auc_ci95_lo": float(np.nanpercentile(b_pra, 2.5)),
                "pr_auc_ci95_hi": float(np.nanpercentile(b_pra, 97.5)),
                "pr_auc_all_mean": float(np.mean(pr_aucs_a)),
                "p_at_r02_mean": float(np.mean(p02s)),
                "p_at_r03_mean": float(np.mean(p03s)),
            }
        )
    _write_csv(tables_dir / "q3b_score_auroc_prauc.csv", q3b_rows)

    # Distributions plot (5 seeds pooled)
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.6))
    axes_flat = axes.ravel()
    pool_err = np.concatenate([d["error_m"] for d in seeds])
    pool_pos = pool_err <= LOC_THRESH_M
    pool_fin = np.concatenate([np.isfinite(d["s"]) for d in seeds])

    plot_specs = [
        ("n_inliers", np.concatenate([d["n_inliers"] for d in seeds]), (0, 35)),
        ("inlier_ratio", np.concatenate([d["inlier_ratio"] for d in seeds]), (0, 0.2)),
        ("s (rms_inliers, m)", np.concatenate([d["s"] for d in seeds]), (0, 5.0)),
        ("mean_inlier_dist (m)", np.concatenate([d["mean_inlier_dist"] for d in seeds]), (0, 5.0)),
        ("rms_all_matches (m)", np.concatenate([d["rms_all_matches"] for d in seeds]), (0, 200.0)),
    ]
    for i_p, (lbl, arr, xlim) in enumerate(plot_specs):
        ax = axes_flat[i_p]
        m_c = pool_fin & pool_pos & np.isfinite(arr)
        m_w = pool_fin & (~pool_pos) & np.isfinite(arr)
        vc = np.clip(arr[m_c], xlim[0], xlim[1])
        vw = np.clip(arr[m_w], xlim[0], xlim[1])
        bins_p = np.linspace(xlim[0], xlim[1], 30)
        ax.hist(vw, bins=bins_p, density=True, alpha=0.5, color="#d62728", label=f"Wrong (>20m, med={np.median(arr[m_w]):.3f})")
        ax.hist(vc, bins=bins_p, density=True, alpha=0.55, color="#2ca02c", label=f"Correct (<=20m, med={np.median(arr[m_c]):.3f})")
        ax.set_xlabel(lbl)
        ax.set_ylabel("Density")
        ax.set_title(f"{lbl} (AUROC={q3b_rows[i_p]['auroc_mean']:.3f})")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.5)
    axes_flat[5].axis("off")
    fig.suptitle("Q3b: Score Distributions — Correct (<=20 m) vs. Incorrect (>20 m), 5 Seeds Pooled")
    fig.tight_layout()
    fig.savefig(str(figs_dir / "q3b_score_distributions.png"), dpi=150)
    plt.close(fig)

    # --- Q3c: Wrong localizations binned by n_inliers + RMS vs count ---
    inl_bins = [
        ("3", 3, 3),
        ("4", 4, 4),
        ("5", 5, 5),
        ("6", 6, 6),
        ("7", 7, 7),
        ("8", 8, 8),
        ("9", 9, 9),
        ("10-12", 10, 12),
        (">=13", 13, 10**6),
    ]
    q3c_rows: list[dict[str, Any]] = []
    for lbl, lo_i, hi_i in inl_bins:
        cnts, fracs, med_s, mean_s, p10_s, p90_s, mean_err = [], [], [], [], [], [], []
        for d in seeds:
            wrong_fin = (d["error_m"] > LOC_THRESH_M) & np.isfinite(d["s"])
            n_wrong = int(wrong_fin.sum())
            bm = wrong_fin & (d["n_inliers"] >= lo_i) & (d["n_inliers"] <= hi_i)
            c = int(bm.sum())
            cnts.append(c)
            fracs.append(c / float(n_wrong) if n_wrong > 0 else 0.0)
            if c > 0:
                sv = d["s"][bm]
                med_s.append(float(np.median(sv)))
                mean_s.append(float(np.mean(sv)))
                p10_s.append(float(np.percentile(sv, 10)))
                p90_s.append(float(np.percentile(sv, 90)))
                mean_err.append(float(np.mean(d["error_m"][bm])))
        q3c_rows.append(
            {
                "n_inliers_bin": lbl,
                "wrong_count_5seed_mean": float(np.mean(cnts)),
                "frac_of_wrong_mean": float(np.mean(fracs)),
                "frac_of_wrong_std": float(np.std(fracs)),
                "s_median_mean": float(np.mean(med_s)) if med_s else float("nan"),
                "s_mean_mean": float(np.mean(mean_s)) if mean_s else float("nan"),
                "s_p10_mean": float(np.mean(p10_s)) if p10_s else float("nan"),
                "s_p90_mean": float(np.mean(p90_s)) if p90_s else float("nan"),
                "error_m_mean": float(np.mean(mean_err)) if mean_err else float("nan"),
            }
        )
    _write_csv(tables_dir / "q3c_wrong_by_inliers.csv", q3c_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    pool_inl = np.concatenate([d["n_inliers"] for d in seeds])
    pool_s = np.concatenate([d["s"] for d in seeds])
    w_m = pool_fin & (~pool_pos)
    c_m = pool_fin & pool_pos
    ax1.scatter(pool_inl[w_m], pool_s[w_m], s=8, alpha=0.25, color="#d62728", label="Wrong (>20 m)")
    ax1.scatter(pool_inl[c_m], pool_s[c_m], s=10, alpha=0.40, color="#2ca02c", label="Correct (<=20 m)")
    ax1.set_xlabel("n_inliers")
    ax1.set_ylabel("RMS Inlier Residual s (m)")
    ax1.set_title("Q3c: s vs. n_inliers (Low s Occurs Frequently at Low n_inliers)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    xs = np.arange(len(q3c_rows))
    ax2.bar(xs, [100.0 * r["frac_of_wrong_mean"] for r in q3c_rows],
            yerr=[100.0 * r["frac_of_wrong_std"] for r in q3c_rows], capsize=3, color="#d62728", alpha=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([r["n_inliers_bin"] for r in q3c_rows])
    ax2.set_xlabel("n_inliers Bin (Among Wrong Localizations)")
    ax2.set_ylabel("Share of Wrong Localizations (%)")
    ax2.set_title("Q3c: Wrong Localizations Concentrate at Low n_inliers")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(str(figs_dir / "q3c_rms_vs_inliers.png"), dpi=150)
    plt.close(fig)

    # --- Q3d: Held-out trajectory segment evaluation (disjoint Dev vs Held-Out w/ 30-frame gap) ---
    js = seeds[0]["j"]
    dev_mask = (js >= 29) & (js <= 449)      # frames 0..449
    hold_mask = (js >= 480) & (js <= 900)    # frames 451..900 (zero frame overlap!)

    # Tune k_min ONLY on Dev for rms_with_min_inliers
    best_k = 3
    best_dev_auc = -1.0
    for k_cand in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16]:
        aucs_dev = []
        for d in seeds:
            err_d = d["error_m"][dev_mask]
            s_d = d["s"][dev_mask]
            inl_d = d["n_inliers"][dev_mask]
            gate_d = np.isfinite(s_d) & (inl_d >= k_cand)
            pc_d, rc_d, _ = _pr_curve_general(err_d, gate_d, -s_d, True, recall_over_correct=True)
            aucs_dev.append(_pr_auc(pc_d, rc_d))
        m_auc = float(np.mean(aucs_dev))
        if m_auc > best_dev_auc:
            best_dev_auc = m_auc
            best_k = k_cand

    variants = [
        ("rms_inliers_only (-s, k_min=3) [baseline/paper]", lambda d, m: (np.isfinite(d["s"][m]), -d["s"][m])),
        (f"rms_with_min_inliers (-s, tuned k_min={best_k})", lambda d, m: (np.isfinite(d["s"][m]) & (d["n_inliers"][m] >= best_k), -d["s"][m])),
        ("inlier_ratio (n_inliers / n_matches)", lambda d, m: (np.isfinite(d["s"][m]), d["inlier_ratio"][m])),
        ("inlier_count (n_inliers)", lambda d, m: (np.isfinite(d["s"][m]), d["n_inliers"][m].astype(np.float64))),
        ("mean_inlier_dist (-mean_inlier_dist)", lambda d, m: (np.isfinite(d["s"][m]), -d["mean_inlier_dist"][m])),
        ("rms_all_matches (-rms_all_matches)", lambda d, m: (np.isfinite(d["s"][m]), -d["rms_all_matches"][m])),
    ]

    q3d_rows: list[dict[str, Any]] = []
    r_grid = np.linspace(0.0, 1.0, 201)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    v_colors = ["#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#8c564b", "#2ca02c"]

    for idx_v, (v_name, v_fn) in enumerate(variants):
        for split_name, smask in [("Dev (j=29..449)", dev_mask), ("Held-Out (j=480..900)", hold_mask)]:
            aurocs, aucs_c, p02s, p03s, max_rs, envs = [], [], [], [], [], []
            for d in seeds:
                err_s = d["error_m"][smask]
                gate_s, sc_s = v_fn(d, smask)
                eff_sc = np.where(gate_s, sc_s, -np.inf)
                aurocs.append(_auroc_binary(err_s <= LOC_THRESH_M, eff_sc))
                pc, rc, _ = _pr_curve_general(err_s, gate_s, sc_s, True, recall_over_correct=True)
                aucs_c.append(_pr_auc(pc, rc))
                max_rs.append(float(rc[-1]) if len(rc) else 0.0)
                lv = precision_at_recall(pc, rc, [0.2, 0.3])
                p02s.append(float(lv[0]))
                p03s.append(float(lv[1]))
                if split_name.startswith("Held-Out"):
                    envs.append(_envelope(pc, rc, r_grid))

            # Bootstrap CI on that split
            n_sp = int(smask.sum())
            bi_sp = _block_bootstrap_indices(n_sp, BOOTSTRAP_BLOCK_STRIDE1, BOOTSTRAP_RESAMPLES, rng)
            b_pra = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
            for b in range(BOOTSTRAP_RESAMPLES):
                bi = bi_sp[b]
                ps_b = []
                for d in seeds:
                    err_s = d["error_m"][smask][bi]
                    g_s, sc_s = v_fn(d, smask)
                    pc_b, rc_b, _ = _pr_curve_general(err_s, g_s[bi], sc_s[bi], True, recall_over_correct=True)
                    ps_b.append(_pr_auc(pc_b, rc_b))
                b_pra[b] = float(np.nanmean(ps_b))

            q3d_rows.append(
                {
                    "split": split_name,
                    "n_windows": n_sp,
                    "variant": v_name,
                    "tuned_k_min_on_dev": best_k if "min_inliers" in v_name else "",
                    "auroc_mean": float(np.mean(aurocs)),
                    "auroc_std": float(np.std(aurocs)),
                    "pr_auc_correct_mean": float(np.mean(aucs_c)),
                    "pr_auc_correct_std": float(np.std(aucs_c)),
                    "pr_auc_ci95_lo": float(np.nanpercentile(b_pra, 2.5)),
                    "pr_auc_ci95_hi": float(np.nanpercentile(b_pra, 97.5)),
                    "max_recall_mean": float(np.mean(max_rs)),
                    "p_at_r02_mean": float(np.nanmean(p02s)) if np.any(np.isfinite(p02s)) else float("nan"),
                    "p_at_r03_mean": float(np.nanmean(p03s)) if np.any(np.isfinite(p03s)) else float("nan"),
                }
            )
            if split_name.startswith("Held-Out"):
                mat = np.vstack(envs)
                val = np.all(np.isfinite(mat), axis=0)
                if np.any(val):
                    mp = np.mean(mat[:, val], axis=0)
                    rx = r_grid[val]
                    ax.plot(rx, mp, color=v_colors[idx_v], linewidth=2.0,
                            label=f"{v_name} (AUC={np.mean(aucs_c):.3f})")

    ax.set_xlabel("Recall = TP / (TP + FN) [Held-Out j=480..900]")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(f"Q3d: Held-Out Segment PR Comparison (k_min={best_k} tuned strictly on Dev)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(str(figs_dir / "q3d_heldout_pr.png"), dpi=150)
    plt.close(fig)
    _write_csv(tables_dir / "q3d_heldout_variants.csv", q3d_rows)


def main() -> None:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    res_dir = _REPO / "results"
    per_query_dir = res_dir / "per_query"
    tables_dir = res_dir / "tables"
    figs_dir = res_dir / "figures"
    npz_dir = _REPO / "cache" / "q1"

    seeds = load_5_seeds(per_query_dir)
    analyze_q1(seeds, tables_dir, figs_dir, npz_dir, rng)
    analyze_q2(seeds, per_query_dir, tables_dir, figs_dir, rng)
    analyze_q3(seeds, tables_dir, figs_dir, rng)
    print("Completed Q1, Q2, and Q3 analysis.")


if __name__ == "__main__":
    main()
