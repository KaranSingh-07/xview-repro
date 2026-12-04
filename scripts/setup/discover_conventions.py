#!/usr/bin/env python
"""
discover_conventions.py – Find the SYNTHIA camera-axis convention.

The raw SYNTHIA pose M has rotation block R with det(R) ≈ −1.  The true
camera-to-world transform is::

    cam_to_world = M @ blkdiag(P, 1)

where P is a 3×3 signed permutation matrix.  We search the 24 candidates
with ``det(R @ P) = +1``, crossed with depth_mode ∈ {z, range}, and score
each by:

(a) **Temporal consistency** – for ~30 sampled F frames k, back-project
    static-class pixels, transform to world, project into frame k+Δ, and
    measure median relative depth error.

(b) **Cross-camera consistency** – for ~30 B frames j, back-project
    static pixels (≤15 m), transform to world, measure median distance
    to the nearest occupied voxel from a voxel set built from F frames
    j−40..j−5 (static pixels ≤25 m, 0.5 m voxels) via ``cKDTree``.

All sampled frames and subsampled pixels are preloaded once before the
48-candidate loop.

Usage
-----
    python scripts/discover_conventions.py \\
        [--root data/synthia/SYNTHIA-SEQS-04-SUMMER] \\
        [--config configs/default.yaml]

Output
------
    configs/conventions.yaml      (if winner is unambiguous)
    reports/convention_topdown_winner.png
    reports/convention_topdown_runner_up.png
"""
from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO / "src"))

from xview.dataset import SynthiaSeq  # noqa: E402
from xview.geometry import (         # noqa: E402
    backproject,
    invert,
    make_convention_matrix,
    project_points,
    transform_points,
)


# =====================================================================
# Data containers
# =====================================================================

class Candidate(NamedTuple):
    """Convention candidate: signed permutation P and depth interpretation."""

    P: np.ndarray            # (3, 3) float64 signed permutation
    depth_mode: str          # 'z' or 'range'
    label: str               # human-readable label


@dataclass(frozen=True)
class PreloadedTemporalPair:
    """Preloaded data for one temporal consistency pair (frame k, k + gap).

    Attributes
    ----------
    pts_cam_by_mode : dict[str, np.ndarray]
        Mapping ``'z'`` / ``'range'`` -> ``(N, 3)`` float32 camera-frame points
        (metres, x right, y down, z forward) for <=5000 sampled static pixels.
    pose_k : np.ndarray, shape (4, 4), dtype float64
        Raw camera-to-world pose ``T_w_ck_raw`` at frame ``k``.
    pose_k2 : np.ndarray, shape (4, 4), dtype float64
        Raw camera-to-world pose ``T_w_ck2_raw`` at frame ``k + gap``.
    depth_k2 : np.ndarray, shape (H, W), dtype float32
        Observed depth map (metres) at frame ``k + gap``.
    """

    pts_cam_by_mode: dict[str, np.ndarray]
    pose_k: np.ndarray
    pose_k2: np.ndarray
    depth_k2: np.ndarray


@dataclass(frozen=True)
class PreloadedFrameCloud:
    """Preloaded subsampled static camera-frame cloud for one frame.

    Attributes
    ----------
    pts_cam_by_mode : dict[str, np.ndarray]
        Mapping ``'z'`` / ``'range'`` -> ``(N, 3)`` float32 camera-frame points
        (metres, x right, y down, z forward).
    pose : np.ndarray, shape (4, 4), dtype float64
        Raw camera-to-world pose ``T_w_c_raw``.
    """

    pts_cam_by_mode: dict[str, np.ndarray]
    pose: np.ndarray


# =====================================================================
# Signed permutation enumeration
# =====================================================================

def _all_signed_permutations() -> list[np.ndarray]:
    """Generate all 48 signed 3×3 permutation matrices.

    Returns
    -------
    list[np.ndarray]
        Each element has shape ``(3, 3)`` and dtype ``float64``.
    """
    mats: list[np.ndarray] = []
    signs = list(itertools.product([-1, 1], repeat=3))
    for perm in itertools.permutations(range(3)):
        for sgn in signs:
            P = np.zeros((3, 3), dtype=np.float64)
            for i, (j, s) in enumerate(zip(perm, sgn)):
                P[i, j] = s
            mats.append(P)
    return mats


def build_candidates(R0: np.ndarray) -> list[Candidate]:
    """Return the 48 convention candidates with ``det(R0 @ P) ≈ +1``.

    Parameters
    ----------
    R0 : np.ndarray, shape (3, 3), dtype float64
        Rotation block from frame-0 raw pose (``det ≈ −1``).

    Returns
    -------
    list[Candidate]
        24 valid signed permutations × 2 depth modes (``'z'``, ``'range'``).
    """
    candidates: list[Candidate] = []
    for P in _all_signed_permutations():
        d = np.linalg.det(R0 @ P)
        if abs(d - 1.0) < 0.1:
            axes = []
            for row in P:
                idx = int(np.argmax(np.abs(row)))
                sign = "+" if row[idx] > 0 else "-"
                axes.append(f"{sign}{'xyz'[idx]}")
            label_str = "".join(axes)
            for dm in ("z", "range"):
                candidates.append(
                    Candidate(P=P.copy(), depth_mode=dm, label=f"{label_str}_{dm}")
                )
    return candidates


# =====================================================================
# Preloading
# =====================================================================

def _subsample_static_pixels(
    depth_m: np.ndarray,
    class_id: np.ndarray,
    static_lut: np.ndarray,
    max_depth_m: float | None,
    max_pixels: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to ``max_pixels`` valid static pixel coordinates ``(ys, xs)``.

    Parameters
    ----------
    depth_m : np.ndarray, shape (H, W), dtype float32
        Depth map in metres (NaN for invalid).
    class_id : np.ndarray, shape (H, W), dtype uint8
        Raw semantic class IDs.
    static_lut : np.ndarray, shape (256,), dtype bool
        Lookup table indicating which class IDs are static.
    max_depth_m : float | None
        Optional maximum depth filter in metres.
    max_pixels : int
        Maximum number of pixels to keep per frame.
    rng : np.random.Generator
        Explicit random number generator for subsampling.

    Returns
    -------
    ys : np.ndarray, shape (N,), dtype int64
    xs : np.ndarray, shape (N,), dtype int64
    """
    mask = static_lut[class_id] & np.isfinite(depth_m)
    if max_depth_m is not None:
        mask &= (depth_m <= max_depth_m)
    ys, xs = np.where(mask)
    if len(ys) > max_pixels:
        idx = rng.choice(len(ys), size=max_pixels, replace=False)
        ys = ys[idx]
        xs = xs[idx]
    return ys, xs


def _preload_frame_cloud(
    ds: SynthiaSeq,
    frame_id: int,
    static_lut: np.ndarray,
    max_depth_m: float | None,
    max_pixels: int,
    min_pixels: int,
    rng: np.random.Generator,
) -> PreloadedFrameCloud | None:
    """Load one frame once, subsample static pixels, and back-project both modes.

    Parameters
    ----------
    ds : SynthiaSeq
        Dataset adapter for the target camera.
    frame_id : int
        Frame index to load.
    static_lut : np.ndarray, shape (256,), dtype bool
        Boolean lookup table for static semantic classes.
    max_depth_m : float | None
        Maximum depth threshold in metres, or ``None``.
    max_pixels : int
        Maximum number of pixels to subsample.
    min_pixels : int
        Minimum valid static pixels required to retain the frame.
    rng : np.random.Generator
        Explicit random number generator.

    Returns
    -------
    PreloadedFrameCloud | None
        ``None`` if fewer than ``min_pixels`` valid static pixels exist.
    """
    depth_m = ds.depth_m(frame_id)
    cid, _ = ds.labels(frame_id)
    ys, xs = _subsample_static_pixels(
        depth_m, cid, static_lut, max_depth_m, max_pixels, rng,
    )
    if len(ys) < min_pixels:
        return None
    K = ds.K
    pts_by_mode = {
        dm: backproject(depth_m, K, dm)[ys, xs, :]
        for dm in ("z", "range")
    }
    return PreloadedFrameCloud(pts_cam_by_mode=pts_by_mode, pose=ds.pose(frame_id))


def preload_temporal_pairs(
    ds: SynthiaSeq,
    sample_frames: list[int],
    frame_gap: int,
    static_lut: np.ndarray,
    max_pixels: int,
    min_pixels: int,
    subsample_seed: int,
) -> list[PreloadedTemporalPair]:
    """Preload all temporal pairs ``(k, k + frame_gap)`` once before search.

    Parameters
    ----------
    ds : SynthiaSeq
        Forward camera dataset adapter (``Omni_F``).
    sample_frames : list[int]
        Sampled frame IDs ``k``.
    frame_gap : int
        Offset Δ to target frame ``k + Δ``.
    static_lut : np.ndarray, shape (256,), dtype bool
        Boolean lookup table for static semantic classes.
    max_pixels : int
        Maximum subsampled static pixels per frame.
    min_pixels : int
        Minimum valid static pixels required per frame.
    subsample_seed : int
        Seed passed to ``np.random.default_rng`` for pixel subsampling.

    Returns
    -------
    list[PreloadedTemporalPair]
    """
    rng = np.random.default_rng(subsample_seed)
    valid_ids = set(ds.frame_ids())
    K = ds.K
    pairs: list[PreloadedTemporalPair] = []

    for k in sample_frames:
        k2 = k + frame_gap
        if k2 not in valid_ids:
            continue
        depth_k = ds.depth_m(k)
        cid_k, _ = ds.labels(k)
        ys, xs = _subsample_static_pixels(
            depth_k, cid_k, static_lut, None, max_pixels, rng,
        )
        if len(ys) < min_pixels:
            continue
        pts_by_mode = {
            dm: backproject(depth_k, K, dm)[ys, xs, :]
            for dm in ("z", "range")
        }
        pairs.append(
            PreloadedTemporalPair(
                pts_cam_by_mode=pts_by_mode,
                pose_k=ds.pose(k),
                pose_k2=ds.pose(k2),
                depth_k2=ds.depth_m(k2),
            )
        )
    return pairs


def preload_cross_camera_data(
    ds_f: SynthiaSeq,
    ds_b: SynthiaSeq,
    sample_b_frames: list[int],
    static_lut: np.ndarray,
    max_depth_b: float,
    db_max_depth: float,
    db_window: tuple[int, int],
    max_pixels: int,
    min_pixels: int,
    subsample_seed: int,
) -> tuple[dict[int, PreloadedFrameCloud], dict[int, PreloadedFrameCloud]]:
    """Preload unique F reference frames and B query frames once before search.

    Parameters
    ----------
    ds_f : SynthiaSeq
        Forward camera dataset adapter (``Omni_F``).
    ds_b : SynthiaSeq
        Backward camera dataset adapter (``Omni_B``).
    sample_b_frames : list[int]
        Sampled ``Omni_B`` frame indices ``j``.
    static_lut : np.ndarray, shape (256,), dtype bool
        Boolean lookup table for static semantic classes.
    max_depth_b : float
        Max depth (metres) for query ``Omni_B`` points.
    db_max_depth : float
        Max depth (metres) for reference ``Omni_F`` points.
    db_window : tuple[int, int]
        Window ``(back_start, back_end)`` so F frames are ``j - back_start .. j - back_end``.
    max_pixels : int
        Maximum subsampled static pixels per frame.
    min_pixels : int
        Minimum valid static pixels required per frame.
    subsample_seed : int
        Seed passed to ``np.random.default_rng`` for pixel subsampling.

    Returns
    -------
    f_clouds : dict[int, PreloadedFrameCloud]
        Preloaded ``Omni_F`` clouds indexed by frame ID.
    b_clouds : dict[int, PreloadedFrameCloud]
        Preloaded ``Omni_B`` clouds indexed by frame ID.
    """
    rng = np.random.default_rng(subsample_seed)
    valid_f_ids = set(ds_f.frame_ids())

    needed_f_ids: set[int] = set()
    for j in sample_b_frames:
        j_start = j - db_window[0]
        j_end = j - db_window[1]
        if j_start < 0:
            continue
        for fi in range(j_start, j_end + 1):
            if fi in valid_f_ids:
                needed_f_ids.add(fi)

    f_clouds: dict[int, PreloadedFrameCloud] = {}
    for fi in sorted(needed_f_ids):
        cloud = _preload_frame_cloud(
            ds_f, fi, static_lut, db_max_depth, max_pixels, min_pixels, rng,
        )
        if cloud is not None:
            f_clouds[fi] = cloud

    b_clouds: dict[int, PreloadedFrameCloud] = {}
    for j in sample_b_frames:
        if j - db_window[0] < 0:
            continue
        cloud = _preload_frame_cloud(
            ds_b, j, static_lut, max_depth_b, max_pixels, min_pixels, rng,
        )
        if cloud is not None:
            b_clouds[j] = cloud

    return f_clouds, b_clouds


# =====================================================================
# Scoring
# =====================================================================

def score_temporal(
    pairs: list[PreloadedTemporalPair],
    K: np.ndarray,
    P: np.ndarray,
    depth_mode: str,
    min_depth_m: float,
) -> float:
    """Median relative depth error when reprojecting preloaded static points.

    For each preloaded pair ``(k, k + Δ)``:
      1. Transform preloaded camera points ``pts_cam`` at frame ``k`` to world
         using ``T_w_ck = pose_k @ blkdiag(P, 1)``.
      2. Transform world points into frame ``k + Δ`` using ``invert(T_w_ck2)``.
      3. Project onto frame ``k + Δ`` image plane and compare predicted vs.
         observed depth.

    Parameters
    ----------
    pairs : list[PreloadedTemporalPair]
        Preloaded frame pairs.
    K : np.ndarray, shape (3, 3), dtype float64
        Camera intrinsic matrix.
    P : np.ndarray, shape (3, 3), dtype float64
        Candidate signed permutation matrix.
    depth_mode : ``"z"`` | ``"range"``
        Candidate depth interpretation.
    min_depth_m : float
        Minimum valid depth in metres.

    Returns
    -------
    float
        Median relative error ``|d_pred - d_obs| / d_obs`` (lower is better).
    """
    P4 = make_convention_matrix(P)
    f = float(K[0, 0])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    errors: list[np.ndarray] = []

    for pair in pairs:
        H, W = pair.depth_k2.shape
        pts_sel = pair.pts_cam_by_mode[depth_mode]

        T_w_ck = pair.pose_k @ P4
        pts_world = transform_points(T_w_ck, pts_sel)

        T_w_ck2 = pair.pose_k2 @ P4
        T_ck2_w = invert(T_w_ck2)
        pts_cam2 = transform_points(T_ck2_w, pts_world)

        front = pts_cam2[:, 2] > min_depth_m
        if front.sum() < 10:
            continue
        uv, z_pred = project_points(pts_cam2[front], K)
        u_i = np.round(uv[:, 0]).astype(int)
        v_i = np.round(uv[:, 1]).astype(int)

        ok = (u_i >= 0) & (u_i < W) & (v_i >= 0) & (v_i < H)
        if ok.sum() < 10:
            continue
        u_i, v_i, z_pred = u_i[ok], v_i[ok], z_pred[ok]
        z_obs = pair.depth_k2[v_i, u_i]

        valid = np.isfinite(z_obs) & (z_obs > min_depth_m)
        if valid.sum() < 10:
            continue

        if depth_mode == "z":
            d_pred = z_pred[valid]
            d_obs = z_obs[valid]
        else:
            x_norm = (u_i[valid].astype(np.float64) - cx) / f
            y_norm = (v_i[valid].astype(np.float64) - cy) / f
            ray_len = np.sqrt(x_norm ** 2 + y_norm ** 2 + 1.0)
            d_pred = z_pred[valid] * ray_len
            d_obs = z_obs[valid]

        rel_err = np.abs(d_pred - d_obs) / d_obs
        errors.append(rel_err)

    if not errors:
        return 999.0
    return float(np.median(np.concatenate(errors)))


def score_cross_camera(
    f_clouds: dict[int, PreloadedFrameCloud],
    b_clouds: dict[int, PreloadedFrameCloud],
    sample_b_frames: list[int],
    P: np.ndarray,
    depth_mode: str,
    voxel_size: float,
    db_window: tuple[int, int],
) -> float:
    """Median nearest-voxel distance for B points vs. F voxel centres via ``cKDTree``.

    Parameters
    ----------
    f_clouds : dict[int, PreloadedFrameCloud]
        Preloaded ``Omni_F`` frame clouds.
    b_clouds : dict[int, PreloadedFrameCloud]
        Preloaded ``Omni_B`` frame clouds.
    sample_b_frames : list[int]
        Sampled ``Omni_B`` frame indices ``j``.
    P : np.ndarray, shape (3, 3), dtype float64
        Candidate signed permutation matrix.
    depth_mode : ``"z"`` | ``"range"``
        Candidate depth interpretation.
    voxel_size : float
        Voxel grid size in metres.
    db_window : tuple[int, int]
        Window ``(back_start, back_end)`` defining F frames ``j - back_start .. j - back_end``.

    Returns
    -------
    float
        Median Euclidean distance (metres) to nearest F voxel centre (lower is better).
    """
    P4 = make_convention_matrix(P)

    # Transform each unique F frame once for this candidate
    f_world: dict[int, np.ndarray] = {}
    for fi, cloud in f_clouds.items():
        T_w_fi = cloud.pose @ P4
        f_world[fi] = transform_points(T_w_fi, cloud.pts_cam_by_mode[depth_mode])

    distances: list[np.ndarray] = []
    for j in sample_b_frames:
        b_cloud = b_clouds.get(j)
        if b_cloud is None:
            continue

        j_start = j - db_window[0]
        j_end = j - db_window[1]
        win_pts = [f_world[fi] for fi in range(j_start, j_end + 1) if fi in f_world]
        if not win_pts:
            continue

        all_f_pts = np.concatenate(win_pts, axis=0)
        voxel_idx = np.floor(all_f_pts / voxel_size).astype(np.int64)
        unique_voxels = np.unique(voxel_idx, axis=0)
        if len(unique_voxels) < 20:
            continue

        voxel_centres = (unique_voxels.astype(np.float64) + 0.5) * voxel_size
        tree = cKDTree(voxel_centres)

        T_w_bj = b_cloud.pose @ P4
        pts_w_b = transform_points(T_w_bj, b_cloud.pts_cam_by_mode[depth_mode])
        dists, _ = tree.query(pts_w_b, k=1)
        distances.append(dists)

    if not distances:
        return 999.0
    return float(np.median(np.concatenate(distances)))


# =====================================================================
# Visualisation
# =====================================================================

def plot_topdown(
    ds_f: SynthiaSeq,
    ds_b: SynthiaSeq,
    P: np.ndarray,
    depth_mode: str,
    out_path: Path,
    label: str,
    rng: np.random.Generator,
    n_frames: int = 50,
    max_depth: float = 20.0,
    max_pixels: int = 2000,
) -> None:
    """Save a top-down (world X–Z) overlay of F and B point clouds.

    Parameters
    ----------
    ds_f : SynthiaSeq
        Forward camera dataset adapter.
    ds_b : SynthiaSeq
        Backward camera dataset adapter.
    P : np.ndarray, shape (3, 3), dtype float64
        Signed permutation matrix.
    depth_mode : ``"z"`` | ``"range"``
        Depth interpretation.
    out_path : Path
        Output PNG file path.
    label : str
        Title label for the figure.
    rng : np.random.Generator
        Explicit random number generator for subsampling.
    n_frames : int
        Approximate number of evenly spaced frames to plot per camera.
    max_depth : float
        Maximum depth in metres to include.
    max_pixels : int
        Maximum points plotted per frame.
    """
    K = ds_f.K
    P4 = make_convention_matrix(P)

    all_pts: dict[str, list[np.ndarray]] = {"F": [], "B": []}
    frame_ids = ds_f.frame_ids()
    step = max(1, len(frame_ids) // n_frames)
    sampled = frame_ids[::step]

    for cam_label, ds in [("F", ds_f), ("B", ds_b)]:
        for fid in sampled:
            depth = ds.depth_m(fid)
            mask = np.isfinite(depth) & (depth <= max_depth)
            ys, xs = np.where(mask)
            if len(ys) > max_pixels:
                idx = rng.choice(len(ys), max_pixels, replace=False)
                ys, xs = ys[idx], xs[idx]
            pts_cam = backproject(depth, K, depth_mode)
            pts_sel = pts_cam[ys, xs, :]
            T_w = ds.pose(fid) @ P4
            pts_w = transform_points(T_w, pts_sel)
            all_pts[cam_label].append(pts_w)

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    for cam_label, colour in [("F", "blue"), ("B", "red")]:
        pts = np.concatenate(all_pts[cam_label], axis=0)
        ax.scatter(pts[:, 0], pts[:, 2], s=0.1, alpha=0.3, c=colour, label=cam_label)
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"Top-down overlay – {label}")
    ax.set_xlabel("world X (m)")
    ax.set_ylabel("world Z (m)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    """Run convention discovery over all 48 candidates and log results."""
    parser = argparse.ArgumentParser(description="Discover SYNTHIA camera convention")
    parser.add_argument(
        "--root",
        type=str,
        default=str(_REPO / "data" / "synthia" / "SYNTHIA-SEQS-04-SUMMER"),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_REPO / "configs" / "default.yaml"),
    )
    args = parser.parse_args()
    root = Path(args.root)
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    cd = cfg["convention_discovery"]
    rng = np.random.default_rng(cd["seed"])
    n_sample = int(cd["n_sample_frames"])
    gap = int(cd["frame_gap_temporal"])
    static_ids = set(cd["static_classes"])
    max_pixels = int(cd["max_pixels_per_frame"])
    subsample_seed = int(cd["subsample_seed"])
    min_depth_m = float(cd["min_depth_m"])
    min_frame_pixels = int(cd["min_frame_pixels"])
    max_depth_b = float(cd["cross_cam_max_depth_m"])
    voxel_sz = float(cd["cross_cam_voxel_size_m"])
    db_max_d = float(cd["cross_cam_db_max_depth_m"])
    db_win = (int(cd["cross_cam_db_frame_window"][0]), int(cd["cross_cam_db_frame_window"][1]))
    min_ratio = float(cd["min_winner_ratio"])

    ds_f = SynthiaSeq(root, "Omni_F")
    ds_b = SynthiaSeq(root, "Omni_B")

    static_lut = np.zeros(256, dtype=bool)
    for sid in static_ids:
        static_lut[sid] = True

    R0 = ds_f.pose(0)[:3, :3]
    candidates = build_candidates(R0)
    print(f"Testing {len(candidates)} candidates …")

    all_ids = ds_f.frame_ids()
    sample_f = sorted(rng.choice(
        [i for i in all_ids if i + gap in all_ids],
        size=min(n_sample, len(all_ids) - gap),
        replace=False,
    ).tolist())
    sample_b = sorted(rng.choice(
        [i for i in all_ids if i >= db_win[0]],
        size=min(n_sample, len(all_ids) - db_win[0]),
        replace=False,
    ).tolist())

    print("Preloading sampled frames once …")
    temporal_pairs = preload_temporal_pairs(
        ds_f, sample_f, gap, static_lut, max_pixels, min_frame_pixels, subsample_seed,
    )
    f_clouds, b_clouds = preload_cross_camera_data(
        ds_f, ds_b, sample_b, static_lut,
        max_depth_b, db_max_d, db_win, max_pixels, min_frame_pixels, subsample_seed,
    )
    print(
        f"  Preloaded {len(temporal_pairs)} temporal pairs, "
        f"{len(f_clouds)} F clouds, {len(b_clouds)} B clouds."
    )

    K = ds_f.K
    results: list[dict] = []
    for i, cand in enumerate(candidates):
        t_score = score_temporal(
            temporal_pairs, K, cand.P, cand.depth_mode, min_depth_m,
        )
        x_score = score_cross_camera(
            f_clouds, b_clouds, sample_b, cand.P, cand.depth_mode, voxel_sz, db_win,
        )
        results.append({
            "candidate": cand,
            "temporal": t_score,
            "cross": x_score,
        })
        if (i + 1) % 8 == 0:
            print(f"  … scored {i + 1}/{len(candidates)}")

    t_vals = np.array([r["temporal"] for r in results])
    x_vals = np.array([r["cross"] for r in results])
    t_min, t_max = t_vals.min(), t_vals.max()
    x_min, x_max = x_vals.min(), x_vals.max()
    t_range = t_max - t_min if t_max > t_min else 1.0
    x_range = x_max - x_min if x_max > x_min else 1.0

    for r in results:
        r["t_norm"] = (r["temporal"] - t_min) / t_range
        r["x_norm"] = (r["cross"] - x_min) / x_range
        r["combined"] = r["t_norm"] + r["x_norm"]

    ranked = sorted(results, key=lambda r: r["combined"])

    print(f"\n{'='*80}")
    print(f"{'Rank':<5} {'Label':<20} {'Temporal':>10} {'Cross':>10} {'Combined':>10}")
    print(f"{'='*80}")
    for i, r in enumerate(ranked[:5]):
        c = r["candidate"]
        print(
            f"{i+1:<5} {c.label:<20} {r['temporal']:>10.6f} "
            f"{r['cross']:>10.4f} {r['combined']:>10.6f}"
        )

    winner = ranked[0]
    runner = ranked[1]
    w = winner["candidate"]
    ru = runner["candidate"]

    report_dir = _REPO / "reports"

    t_ratio = runner["temporal"] / max(winner["temporal"], 1e-12)
    x_ratio = runner["cross"] / max(winner["cross"], 1e-12)
    print(f"\nWinner / runner-up ratio:  temporal={t_ratio:.2f}×  cross={x_ratio:.2f}×")

    plot_topdown(ds_f, ds_b, w.P, w.depth_mode,
                 report_dir / "convention_topdown_winner.png",
                 f"Winner: {w.label}", rng)
    plot_topdown(ds_f, ds_b, ru.P, ru.depth_mode,
                 report_dir / "convention_topdown_runner_up.png",
                 f"Runner-up: {ru.label}", rng)

    if t_ratio < min_ratio or x_ratio < min_ratio:
        print(
            f"\n⚠  Winner is NOT {min_ratio}× better in both metrics.\n"
            f"   NOT writing conventions.yaml.\n"
            f"   Diagnostics: temporal ratio={t_ratio:.2f}, cross ratio={x_ratio:.2f}\n"
            f"   Inspect the top-down PNGs and decide manually."
        )
        sys.exit(1)

    conv_path = _REPO / "configs" / "conventions.yaml"
    conv = {
        "convention": {
            "depth_mode": w.depth_mode,
            "P": w.P.tolist(),
            "label": w.label,
            "temporal_score": float(winner["temporal"]),
            "cross_score": float(winner["cross"]),
            "config_snapshot": cd,
        }
    }
    with open(conv_path, "w") as fh:
        yaml.dump(conv, fh, default_flow_style=False, sort_keys=False)
    print(f"\n✓ Wrote {conv_path}")
    print(f"  depth_mode = {w.depth_mode}")
    print(f"  P =\n{w.P}")


if __name__ == "__main__":
    main()
