#!/usr/bin/env python
"""Q1e: Ground-truth Omni_B-to-Omni_F alignment sanity check.

Projects static-class pixels (Building..Pole, Traffic-sign) from sampled Omni_B
windows into the Omni_F world coordinate frame via ``T_world_B = pose_B @ P4``
and measures nearest-neighbor 3D Euclidean distances (cKDTree) to Omni_F's
static-class world point cloud, plus frame-to-frame F/B translation diffs.
Writes ``reports/audit/q1/q1e_gt_alignment.csv``.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.blobs import load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.geometry import backproject, make_convention_matrix, transform_points  # noqa: E402


def _static_world_points(
    seq: SynthiaSeq,
    fid: int,
    P4: np.ndarray,
    depth_mode: str,
    static_lut: np.ndarray,
    max_depth_m: float,
    max_pts: int,
    rng: np.random.Generator,
) -> np.ndarray:
    cid, _ = seq.labels(fid)
    dep = seq.depth_m(fid)
    mask = static_lut[cid] & np.isfinite(dep) & (dep > 0.5) & (dep <= max_depth_m)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float64)
    if len(xs) > max_pts:
        sel = rng.choice(len(xs), size=max_pts, replace=False)
        ys, xs = ys[sel], xs[sel]
    pts_cam_all = backproject(dep, seq.K, depth_mode)
    pts_cam = pts_cam_all[ys, xs].astype(np.float64)
    T_w_c = seq.pose(fid) @ P4
    return transform_points(T_w_c, pts_cam)


def main() -> None:
    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(_REPO / "configs" / "conventions.yaml")
    P4 = make_convention_matrix(conv.P)

    root = _REPO / cfg["dataset"]["root"]
    seq_f = SynthiaSeq(root, cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(root, cfg["pipeline"]["query_camera"])

    static_ids = [2, 3, 4, 5, 6, 7, 9]
    static_lut = np.zeros(256, dtype=bool)
    for c in static_ids:
        static_lut[c] = True

    rng = np.random.default_rng(0)
    f_ids = seq_f.frame_ids()
    b_ids = seq_b.frame_ids()

    # Prebuild Omni_F world static cloud (dense every-3-frames sampling <= 25 m)
    f_cloud_parts = []
    for fid in f_ids[::3]:
        pts = _static_world_points(seq_f, fid, P4, conv.depth_mode, static_lut, 25.0, 4000, rng)
        if len(pts) > 0:
            f_cloud_parts.append(pts)
    f_cloud = np.vstack(f_cloud_parts)
    tree = cKDTree(f_cloud)

    sample_js = np.linspace(29, b_ids[-1], 10, dtype=int).tolist()
    rows = []
    for j in sample_js:
        # Check static points from end frame j of Omni_B against Omni_F world map
        b_pts = _static_world_points(seq_b, j, P4, conv.depth_mode, static_lut, 20.0, 5000, rng)
        dists, _ = tree.query(b_pts, k=1)
        pos_f = seq_f.pose(j)[:3, 3]
        pos_b = seq_b.pose(j)[:3, 3]
        fb_trans_diff = float(np.linalg.norm(pos_f - pos_b))
        rows.append(
            {
                "j": int(j),
                "n_b_static_pts": int(len(b_pts)),
                "fb_pose_trans_diff_m": fb_trans_diff,
                "nn_median_m": float(np.median(dists)),
                "nn_mean_m": float(np.mean(dists)),
                "nn_p90_m": float(np.percentile(dists, 90)),
                "nn_within_1m_frac": float(np.mean(dists <= 1.0)),
                "nn_within_2m_frac": float(np.mean(dists <= 2.0)),
            }
        )

    out_csv = _REPO / "results" / "tables" / "q1e_gt_alignment.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(
        f"Q1e GT alignment ({len(rows)} windows): "
        f"median NN={np.mean([r['nn_median_m'] for r in rows]):.3f}m, "
        f"p90 NN={np.mean([r['nn_p90_m'] for r in rows]):.3f}m, "
        f"max F-B pose diff={max(r['fb_pose_trans_diff_m'] for r in rows):.4f}m"
    )
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    main()
