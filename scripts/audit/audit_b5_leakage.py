#!/usr/bin/env python
"""Task B5: Selection protocol & Dev/Held-Out spatial leakage check.

Checks Euclidean 3D and 2D (XZ) proximity between Held-Out query camera poses
(j=480..900, Omni_B) and Dev query camera poses (j=29..449, Omni_B), plus
inventories local SYNTHIA datasets without touching network or files.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.blobs import load_convention  # noqa: E402
from xview.geometry import make_convention_matrix  # noqa: E402

_TABLES = _REPO / "results" / "tables"
_CACHE = _REPO / "cache" / "audit"


def main() -> None:
    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(_REPO / "configs" / "conventions.yaml")
    p4 = make_convention_matrix(conv.P)

    synthia_root = _REPO / "data" / "synthia"
    local_seqs = sorted([p.name for p in synthia_root.iterdir() if p.is_dir()]) if synthia_root.is_dir() else []

    with open(_REPO / "reports" / ".seq_cache.pkl", "rb") as fh:
        cache = pickle.load(fh)

    poses_b = cache.poses_b
    all_js = np.array(sorted(k for k in poses_b.keys() if k >= 29), dtype=np.int64)
    dev_js = all_js[(all_js >= 29) & (all_js <= 449)]
    hold_js = all_js[(all_js >= 480) & (all_js <= 900)]
    gap_js = all_js[(all_js > 449) & (all_js < 480)]

    def _positions(js_arr: np.ndarray) -> np.ndarray:
        pts = [(poses_b[int(j)] @ p4)[:3, 3] for j in js_arr]
        return np.asarray(pts, dtype=np.float64)

    dev_pos = _positions(dev_js)
    hold_pos = _positions(hold_js)
    all_pos = _positions(all_js)

    # Full sequence path length (meters)
    diffs = np.linalg.norm(np.diff(all_pos, axis=0), axis=1)
    path_len_m = float(np.sum(diffs))

    # Distance from each Held-Out query pose to nearest Dev query pose
    dmat_3d = np.linalg.norm(hold_pos[:, None, :] - dev_pos[None, :, :], axis=2)
    min_d_3d = np.min(dmat_3d, axis=1)
    # 2D horizontal distance (SYNTHIA world X-Z plane; also report X-Y just in case)
    dmat_xz = np.linalg.norm(hold_pos[:, None, [0, 2]] - dev_pos[None, :, [0, 2]], axis=2)
    min_d_xz = np.min(dmat_xz, axis=1)

    thresholds = [5.0, 10.0, 20.0, 30.0, 50.0]
    fracs_3d = {str(int(t)): float(np.mean(min_d_3d <= t)) for t in thresholds}
    counts_3d = {str(int(t)): int(np.sum(min_d_3d <= t)) for t in thresholds}

    # Closest pair diagnostics
    flat_idx = int(np.argmin(dmat_3d))
    hi, di = divmod(flat_idx, len(dev_js))
    closest_hold_j = int(hold_js[hi])
    closest_dev_j = int(dev_js[di])
    closest_dist_m = float(dmat_3d[hi, di])

    # Segment bounding boxes & displacement
    dev_span = np.ptp(dev_pos, axis=0).tolist()
    hold_span = np.ptp(hold_pos, axis=0).tolist()

    payload: dict[str, Any] = {
        "local_synthia_sequences": local_seqs,
        "sequence_frames_cached": len(cache.poses_b),
        "total_query_windows_stride1": len(all_js),
        "total_trajectory_path_m": path_len_m,
        "dev_j_range": [int(dev_js[0]), int(dev_js[-1])],
        "dev_n_queries": len(dev_js),
        "gap_j_range": [int(gap_js[0]), int(gap_js[-1])] if len(gap_js) else [],
        "gap_n_queries": len(gap_js),
        "hold_j_range": [int(hold_js[0]), int(hold_js[-1])],
        "hold_n_queries": len(hold_js),
        "min_dist_heldout_to_dev_3d_m": {
            "min": float(np.min(min_d_3d)),
            "p10": float(np.percentile(min_d_3d, 10)),
            "median": float(np.median(min_d_3d)),
            "mean": float(np.mean(min_d_3d)),
            "max": float(np.max(min_d_3d)),
        },
        "heldout_within_m_counts_3d": counts_3d,
        "heldout_within_m_frac_3d": fracs_3d,
        "heldout_within_20m_frac_xz": float(np.mean(min_d_xz <= 20.0)),
        "closest_pair": {
            "heldout_j": closest_hold_j,
            "dev_j": closest_dev_j,
            "dist_3d_m": closest_dist_m,
        },
        "dev_bbox_ptp_xyz_m": dev_span,
        "hold_bbox_ptp_xyz_m": hold_span,
    }

    json_path = _TABLES / "b5_selection_leakage.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    # Per-Held-Out CSV
    csv_path = _CACHE / "b5_heldout_dev_proximity.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["heldout_j", "nearest_dev_j", "min_dist_3d_m", "min_dist_xz_m"])
        for idx, hj in enumerate(hold_js):
            di_row = int(np.argmin(dmat_3d[idx]))
            w.writerow([int(hj), int(dev_js[di_row]), float(min_d_3d[idx]), float(min_d_xz[idx])])

    md = [
        "# Task B5: Selection Protocol, Local Data Inventory & Dev/Held-Out Leakage Check",
        "",
        "## 1. Local SYNTHIA Dataset Check",
        "",
        f"- **Local directories in `data/synthia/`**: `{local_seqs}` (only 1 sequence on disk: `SYNTHIA-SEQS-04-SUMMER`, `901` frames `0..900`, total `Omni_B` path length `{path_len_m:.1f} m`).",
        "- Because no held-out SYNTHIA sequence (e.g., Seq 02 / 05 / Winter / Fall) exists locally, Q3d used a temporal block split of `SYNTHIA-SEQS-04-SUMMER` into `Dev` and `Held-Out` with a 30-frame buffer gap so no query window shares a single camera frame.",
        "",
        "## 2. Disjoint Split & Spatial Proximity / Leakage Check",
        "",
        f"- **Dev**: `j = {dev_js[0]}..{dev_js[-1]}` (`{len(dev_js)}` windows; camera frames `0..449`).",
        f"- **Buffer Gap (excluded)**: `j = 450..479` (`{len(gap_js)}` windows; guarantees zero frame overlap between Dev and Held-Out 30-frame windows).",
        f"- **Held-Out**: `j = {hold_js[0]}..{hold_js[-1]}` (`{len(hold_js)}` windows; camera frames `451..900`).",
        f"- **Nearest Dev pose distance from Held-Out (3D Euclidean)**: min `{payload['min_dist_heldout_to_dev_3d_m']['min']:.2f} m` (`j={closest_hold_j}` vs `dev j={closest_dev_j}`), median `{payload['min_dist_heldout_to_dev_3d_m']['median']:.2f} m`, mean `{payload['min_dist_heldout_to_dev_3d_m']['mean']:.2f} m`, max `{payload['min_dist_heldout_to_dev_3d_m']['max']:.2f} m`.",
        "",
        "| Radius `r` | Held-Out queries within `r` of any Dev pose (`3D`) | Fraction |",
        "|---:|---:|---:|",
    ]
    for t in thresholds:
        k = str(int(t))
        md.append(f"| <= {k} m | {counts_3d[k]} / {len(hold_js)} | {fracs_3d[k]*100:.2f}% |")

    md.extend(
        [
            "",
            "## 3. Selection Protocol Note",
            "",
            "- **Shared `G_db` vs. Query Independence**: Both Dev and Held-Out localizations query against the **same `Omni_F` `G_db`** (as required by global localization inside the sequence map). Frame-level query independence holds (`0` shared query frames due to the 30-frame gap), and spatial overlap at `<= 20 m` is **"
            f"{fracs_3d['20']*100:.2f}%** ({counts_3d['20']}/{len(hold_js)} Held-Out queries near the split boundary or revisit)."
            "",
            "- **Tuned vs. Untuned Methods**: Only `rms_with_min_inliers (-s, k_min)` selected a hyperparameter (`k_min=9`) on Dev (`j=29..449`) before evaluation on Held-Out; fixed parameter-free baselines (`-s` baseline, `n_inliers`, `inlier_ratio`, `-mean_inlier_dist`, `-rms_all_matches`) required zero Dev tuning.",
            "",
        ]
    )
    md_path = _CACHE / "b5_selection_leakage.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Saved {json_path}, {csv_path}, and {md_path}")


if __name__ == "__main__":
    main()
