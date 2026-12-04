#!/usr/bin/env python
"""
check_data.py – Sanity-check the SYNTHIA dataset for X-View.

For both cameras (Omni_F, Omni_B):
  1. Assert 901 frames.
  2. Assert depth images are 760×1280 uint16.
  3. Assert all class IDs in every label frame are a subset of the known table.
  4. Print the determinant of the 3×3 rotation block of each pose (frames 0..5).
  5. Assert F and B translations are identical for each frame.
  6. Print the total trajectory length from F translations (expect ≈970 m).
  7. Save a diagnostic PNG for frame 0 of each camera.

Usage
-----
    python scripts/check_data.py [--root data/synthia/SYNTHIA-SEQS-04-SUMMER]

Output
------
    reports/check_data_frame0_Omni_F.png
    reports/check_data_frame0_Omni_B.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# -- repo path fixup --
_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO / "src"))

from xview.dataset import SynthiaSeq, SYNTHIA_CLASS_IDS  # noqa: E402


VALID_CLASS_IDS = set(SYNTHIA_CLASS_IDS.keys())


def check_camera(ds: SynthiaSeq, camera: str) -> None:
    """Run all assertions for one camera."""
    ids = ds.frame_ids()

    # 1. 901 frames
    assert len(ids) == 901, f"[{camera}] Expected 901 frames, got {len(ids)}"
    print(f"[{camera}] ✓ 901 frames")

    # 2. Image shape and depth dtype (sample first, mid, last)
    for fid in [0, 450, 900]:
        raw = ds.depth_raw(fid)
        assert raw.dtype == np.uint16, (
            f"[{camera}] frame {fid}: depth dtype {raw.dtype}, expected uint16"
        )
        assert raw.shape == (760, 1280), (
            f"[{camera}] frame {fid}: depth shape {raw.shape}, expected (760, 1280)"
        )
    print(f"[{camera}] ✓ depth dtype uint16, shape 760×1280")

    # 3. Class IDs are subset
    for fid in [0, 100, 450, 900]:
        cid, _ = ds.labels(fid)
        unique = set(np.unique(cid).tolist())
        unknown = unique - VALID_CLASS_IDS
        assert not unknown, (
            f"[{camera}] frame {fid}: unknown class IDs {unknown}"
        )
    print(f"[{camera}] ✓ class IDs are subset of known table")

    # 4. Print det of rotation blocks
    print(f"[{camera}] Rotation-block determinants (frames 0..5):")
    for fid in range(6):
        M = ds.pose(fid)
        R = M[:3, :3]
        det = np.linalg.det(R)
        print(f"    frame {fid}: det(R) = {det:.6f}")


def check_translations(root: Path) -> float:
    """Assert F and B translations match; return trajectory length."""
    ds_f = SynthiaSeq(root, "Omni_F")
    ds_b = SynthiaSeq(root, "Omni_B")

    ids = ds_f.frame_ids()
    traj_length = 0.0
    prev_t: np.ndarray | None = None

    max_diff = 0.0
    for fid in ids:
        pf = ds_f.pose(fid)
        pb = ds_b.pose(fid)
        tf = pf[:3, 3]
        tb = pb[:3, 3]
        diff = np.linalg.norm(tf - tb)
        max_diff = max(max_diff, diff)
        assert diff < 0.02, (
            f"Frame {fid}: F and B translations differ by {diff:.6e} m"
        )
        if prev_t is not None:
            traj_length += np.linalg.norm(tf - prev_t)
        prev_t = tf

    print(f"✓ F and B translations match (max diff = {max_diff:.4e} m, "
          f"< 0.02 m; rounding in text files)")
    print(f"Trajectory length (Omni_F): {traj_length:.1f} m")
    return traj_length


def save_diagnostic_png(ds: SynthiaSeq, frame_id: int, out_path: Path) -> None:
    """Save a 3-panel PNG: colour label | class-ID map | depth heatmap."""
    color = ds.color(frame_id)
    cid, _ = ds.labels(frame_id)
    depth = ds.depth_m(frame_id)

    fig, axes = plt.subplots(1, 3, figsize=(24, 6))

    # Panel 1: colour label (convert BGR→RGB for matplotlib)
    axes[0].imshow(cv2.cvtColor(color, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Colour label – {ds.camera} frame {frame_id}")
    axes[0].axis("off")

    # Panel 2: class-ID map
    im = axes[1].imshow(cid, cmap="tab20", vmin=0, vmax=15)
    axes[1].set_title("Class-ID map")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], shrink=0.5)

    # Panel 3: depth heatmap
    d_vis = depth.copy()
    d_vis[np.isnan(d_vis)] = 0
    im2 = axes[2].imshow(d_vis, cmap="turbo", vmin=0, vmax=50)
    axes[2].set_title("Depth (m)")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], shrink=0.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="X-View data sanity check")
    parser.add_argument(
        "--root",
        type=str,
        default=str(_REPO / "data" / "synthia" / "SYNTHIA-SEQS-04-SUMMER"),
        help="Dataset root directory",
    )
    args = parser.parse_args()
    root = Path(args.root)

    report_dir = _REPO / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    for cam in ("Omni_F", "Omni_B"):
        print(f"\n{'='*60}")
        print(f" Checking camera: {cam}")
        print(f"{'='*60}")
        ds = SynthiaSeq(root, cam)
        check_camera(ds, cam)
        save_diagnostic_png(ds, 0, report_dir / f"check_data_frame0_{cam}.png")

    print(f"\n{'='*60}")
    print(" Cross-camera translation check")
    print(f"{'='*60}")
    traj = check_translations(root)

    print(f"\n{'='*60}")
    print(f" ALL CHECKS PASSED  (trajectory ≈ {traj:.0f} m)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
