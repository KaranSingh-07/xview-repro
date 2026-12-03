"""
Evaluation metrics and CSV export for X-View reproduction (Sec. IV-C).

Implements:
  * ``loc_error(T_est, T_gt)`` – Euclidean translation error in metres
  * ``is_correct(errors, t_L)`` – boolean mask ``errors <= t_L``
  * ``pr_curve(errors, s, t_c_grid, t_L)`` – precision/recall across residual thresholds ``t_c``
  * ``pr_curve_inliers(errors, n_inliers, s, tau_grid, t_L)`` – precision/recall across min-inlier thresholds ``tau``
  * ``success_curve(errors, accepted, d_grid)`` – success rate across distance thresholds ``d``
  * ``precision_at_recall(precision, recall, levels)`` – interpolated precision at target recall levels
  * ``export_results_csv(rows, out_path)`` – per-query CSV writer

Paper reference
---------------
Sec. IV-C: Localization Performance Evaluation.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class QueryResult:
    """Single query window evaluation record exported to CSV.

    Attributes
    ----------
    j : int
        Ending frame index of the query window.
    error_m : float
        Euclidean translation error (metres) of ``T_db_cam_j`` vs. ground truth.
    s : float
        Inlier RMS residual (metres) from the back-end (``inf`` if < 3 inliers).
    n_inliers : int
        Number of geometric inliers.
    n_q_vertices : int
        Number of vertices in ``G_q``.
    n_matches : int
        Number of descriptor correspondence pairs passed to the back-end.
    t_graph_ms : float
        Time (ms) to construct ``G_q``.
    t_desc_ms : float
        Time (ms) to extract random-walk descriptors for ``G_q``.
    t_match_ms : float
        Time (ms) to match ``G_q`` descriptors against ``DbIndex``.
    t_backend_ms : float
        Time (ms) for the geometric back-end.
    t_total_ms : float
        Total per-query runtime (ms), including ``t_blob_ms``.
    t_blob_ms : float
        Time (ms) for single-frame blob extraction (``extract_blobs``).
    """

    j: int
    error_m: float
    s: float
    n_inliers: int
    n_q_vertices: int
    n_matches: int
    t_graph_ms: float
    t_desc_ms: float
    t_match_ms: float
    t_backend_ms: float
    t_total_ms: float
    t_blob_ms: float = 0.0


def loc_error(T_est: np.ndarray, T_gt: np.ndarray) -> float:
    """Compute Euclidean translation error (metres) between estimated and GT poses.

    Parameters
    ----------
    T_est : np.ndarray, shape (4, 4)
        Estimated camera pose in the DB/world frame.
    T_gt : np.ndarray, shape (4, 4)
        Ground-truth camera pose in the DB/world frame.

    Returns
    -------
    float
        ``||T_est[:3, 3] - T_gt[:3, 3]||_2`` in metres.

    Paper reference: Sec. IV-C.
    """
    est = np.asarray(T_est, dtype=np.float64)
    gt = np.asarray(T_gt, dtype=np.float64)
    return float(np.linalg.norm(est[:3, 3] - gt[:3, 3]))


def is_correct(errors: np.ndarray | Sequence[float], t_L: float) -> np.ndarray:
    """Return boolean correctness mask ``error <= t_L``.

    Parameters
    ----------
    errors : array-like, shape (N,)
        Translation errors in metres.
    t_L : float
        Correctness threshold in metres.

    Returns
    -------
    np.ndarray, shape (N,), dtype bool
    """
    return np.asarray(errors, dtype=np.float64) <= float(t_L)


def pr_curve(
    errors: np.ndarray | Sequence[float],
    s: np.ndarray | Sequence[float],
    t_c_grid: np.ndarray | Sequence[float],
    t_L: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute precision-recall curve across residual acceptance thresholds ``t_c``.

    A query is accepted at threshold ``t_c`` iff ``np.isfinite(s) & (s <= t_c)``.
    Among ``N`` queries:
      * ``precision = TP / n_accepted`` (``1.0`` when ``n_accepted == 0``)
      * ``recall    = TP / N``

    Parameters
    ----------
    errors : array-like, shape (N,)
        Translation errors in metres.
    s : array-like, shape (N,)
        Back-end RMS residuals in metres (``inf`` if rejected).
    t_c_grid : array-like, shape (G,)
        Grid of residual acceptance thresholds (metres).
    t_L : float
        Localization error threshold (metres) defining a true positive.

    Returns
    -------
    precision : np.ndarray, shape (G,), dtype float64
    recall : np.ndarray, shape (G,), dtype float64
    thresholds : np.ndarray, shape (G,), dtype float64

    Paper reference: Sec. IV-C (precision-recall evaluation).
    """
    err_arr = np.asarray(errors, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    grid = np.asarray(t_c_grid, dtype=np.float64)
    N = len(err_arr)

    precision = np.empty(len(grid), dtype=np.float64)
    recall = np.empty(len(grid), dtype=np.float64)
    correct_mask = is_correct(err_arr, t_L)

    for idx, t_c in enumerate(grid):
        accepted = np.isfinite(s_arr) & (s_arr <= t_c)
        n_acc = int(accepted.sum())
        tp = int((accepted & correct_mask).sum())
        precision[idx] = (tp / float(n_acc)) if n_acc > 0 else 1.0
        recall[idx] = (tp / float(N)) if N > 0 else 0.0

    return precision, recall, grid


def pr_curve_inliers(
    errors: np.ndarray | Sequence[float],
    n_inliers: np.ndarray | Sequence[int],
    s: np.ndarray | Sequence[float],
    tau_grid: np.ndarray | Sequence[int],
    t_L: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute precision-recall curve across minimum inlier-count thresholds ``tau``.

    A query is accepted at threshold ``tau`` iff
    ``np.isfinite(s) & (n_inliers >= tau)``.  Positives are queries whose true
    localisation error satisfies ``errors <= t_L`` (``p_total = TP + FN``):
      * ``precision = TP / n_accepted`` (``1.0`` when ``n_accepted == 0``)
      * ``recall    = TP / (TP + FN)`` (``0.0`` when ``TP + FN == 0``)

    Parameters
    ----------
    errors : array-like, shape (N,)
        Translation errors in metres.
    n_inliers : array-like, shape (N,), dtype int
        Geometric consensus inlier counts per query.
    s : array-like, shape (N,)
        Back-end RMS residuals in metres (``inf`` if rejected).
    tau_grid : array-like, shape (G,), dtype int
        Minimum inlier-count acceptance thresholds ``tau``.
    t_L : float
        Localization error threshold (metres) defining a positive query.

    Returns
    -------
    precision : np.ndarray, shape (G,), dtype float64
    recall : np.ndarray, shape (G,), dtype float64
    thresholds : np.ndarray, shape (G,), dtype int64

    Paper reference: Sec. IV-C (precision-recall evaluation).
    """
    err_arr = np.asarray(errors, dtype=np.float64)
    inl_arr = np.asarray(n_inliers, dtype=np.int64)
    s_arr = np.asarray(s, dtype=np.float64)
    grid = np.asarray(tau_grid, dtype=np.int64)

    precision = np.empty(len(grid), dtype=np.float64)
    recall = np.empty(len(grid), dtype=np.float64)
    correct_mask = is_correct(err_arr, t_L)
    p_total = int(correct_mask.sum())
    valid_pose = np.isfinite(s_arr)

    for idx, tau in enumerate(grid):
        accepted = valid_pose & (inl_arr >= int(tau))
        n_acc = int(accepted.sum())
        tp = int((accepted & correct_mask).sum())
        precision[idx] = (tp / float(n_acc)) if n_acc > 0 else 1.0
        recall[idx] = (tp / float(p_total)) if p_total > 0 else 0.0

    return precision, recall, grid


def success_curve(
    errors: np.ndarray | Sequence[float],
    accepted: np.ndarray | Sequence[bool],
    d_grid: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Compute localization success fraction across error thresholds ``d_grid``.

    Success at threshold ``d`` is ``mean(accepted & (errors <= d))``.

    Parameters
    ----------
    errors : array-like, shape (N,)
        Translation errors in metres.
    accepted : array-like, shape (N,), dtype bool
        Whether each query produced a valid accepted pose.
    d_grid : array-like, shape (D,)
        Distance thresholds in metres.

    Returns
    -------
    np.ndarray, shape (D,), dtype float64
        Fraction of queries accepted and within ``d`` metres.

    Paper reference: Sec. IV-C.
    """
    err_arr = np.asarray(errors, dtype=np.float64)
    acc_arr = np.asarray(accepted, dtype=bool)
    grid = np.asarray(d_grid, dtype=np.float64)
    if len(err_arr) == 0:
        return np.zeros(len(grid), dtype=np.float64)

    return np.array(
        [float(np.mean(acc_arr & (err_arr <= d))) for d in grid],
        dtype=np.float64,
    )


def precision_at_recall(
    precision: np.ndarray | Sequence[float],
    recall: np.ndarray | Sequence[float],
    levels: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Evaluate precision at target recall levels using the PR upper envelope.

    For each target recall ``r`` in ``levels``, returns
    ``max(precision[recall >= r])``, or ``np.nan`` if ``r`` exceeds the
    maximum achieved recall.

    Parameters
    ----------
    precision : array-like, shape (G,)
    recall : array-like, shape (G,)
    levels : array-like, shape (L,)
        Target recall levels in ``[0, 1]``.

    Returns
    -------
    np.ndarray, shape (L,), dtype float64
    """
    p_arr = np.asarray(precision, dtype=np.float64)
    r_arr = np.asarray(recall, dtype=np.float64)
    lvl_arr = np.asarray(levels, dtype=np.float64)

    out = np.full(len(lvl_arr), np.nan, dtype=np.float64)
    for idx, r_target in enumerate(lvl_arr):
        mask = r_arr >= r_target
        if np.any(mask):
            out[idx] = float(np.max(p_arr[mask]))
    return out


def export_results_csv(rows: Sequence[QueryResult], out_path: str | Path) -> None:
    """Export per-query evaluation results to a CSV file.

    Parameters
    ----------
    rows : Sequence[QueryResult]
        One ``QueryResult`` per evaluated query window.
    out_path : str | Path
        Destination CSV file path.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "j",
        "error_m",
        "s",
        "n_inliers",
        "n_q_vertices",
        "n_matches",
        "t_blob_ms",
        "t_graph_ms",
        "t_desc_ms",
        "t_match_ms",
        "t_backend_ms",
        "t_total_ms",
    ]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
