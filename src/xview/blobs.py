"""
Semantic blob extraction for X-View reproduction (Sec. III-B).

Extracts 3-D semantic instance/component blobs from a 2-D semantic class
image and aligned depth map:
  1. Per kept class, form a binary mask.
  2. Morphological closing (dilate then erode) with an elliptical kernel.
  3. Connected components (8-connectivity).
  4. Filter out blobs smaller than ``min_blob_px``.
  5. Compute each blob's 3-D camera-frame centre as the per-axis median of
     back-projected valid-depth pixels (optionally capped at ``max_depth_m``).

Paper reference
---------------
Sec. III-B: Semantic Graph Extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import cv2
import numpy as np

from xview.geometry import get_ray_grid


@dataclass(frozen=True)
class ConventionConfig:
    """Camera axis and depth convention loaded from ``configs/conventions.yaml``.

    Attributes
    ----------
    P : np.ndarray, shape (3, 3), dtype float64
        Signed permutation matrix fixing SYNTHIA pose mirroring.
    depth_mode : ``"z"`` | ``"range"``
        Interpretation of depth values during back-projection.
    """

    P: np.ndarray
    depth_mode: str = "z"


@dataclass(frozen=True)
class BlobConfig:
    """Configuration for semantic blob extraction (from ``configs/default.yaml``).

    Attributes
    ----------
    kept_class_ids : tuple[int, ...]
        Semantic class IDs to retain when extracting blobs.
    morph_kernel_px : int
        Diameter (pixels) of the elliptical dilate/erode kernel.
    connectivity : int
        Connected-components connectivity (4 or 8).
    min_blob_px : int
        Minimum connected-component pixel area to retain a blob.
    max_depth_m : float | None
        Optional maximum valid depth in metres; pixels beyond this are
        excluded from back-projection and median calculation.
    """

    kept_class_ids: tuple[int, ...]
    morph_kernel_px: int = 4
    connectivity: int = 8
    min_blob_px: int = 50
    max_depth_m: float | None = 100.0

    @classmethod
    def from_dict(cls, cfg: dict) -> BlobConfig:
        """Construct ``BlobConfig`` from the parsed ``configs/default.yaml`` dict.

        Parameters
        ----------
        cfg : dict
            Top-level YAML dictionary containing ``classes`` and ``blobs``.

        Returns
        -------
        BlobConfig
        """
        blobs_cfg = cfg["blobs"]
        kept = tuple(int(c) for c in cfg["classes"]["kept_ids"])
        max_d = blobs_cfg.get("max_depth_m", None)
        return cls(
            kept_class_ids=kept,
            morph_kernel_px=int(blobs_cfg["morph_kernel_px"]),
            connectivity=int(blobs_cfg["connectivity"]),
            min_blob_px=int(blobs_cfg["min_blob_px"]),
            max_depth_m=float(max_d) if max_d is not None else None,
        )


@dataclass(frozen=True)
class Blob:
    """Single 3-D semantic blob extracted from one camera frame.

    Attributes
    ----------
    class_id : int
        Semantic class ID (from ``kept_class_ids``).
    centre_cam : np.ndarray, shape (3,), dtype float64
        Per-axis median 3-D position in metres in the standard camera frame
        (``x`` right, ``y`` down, ``z`` forward).
    area_px : int
        Pixel area of the connected component after morphological closing.
    """

    class_id: int
    centre_cam: np.ndarray
    area_px: int


@lru_cache(maxsize=16)
def _morph_kernel(ksize: int) -> np.ndarray:
    """Return cached elliptical structuring element."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    k.setflags(write=False)
    return k


def _fast_median_3(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Compute exact per-axis median of finite 1-D arrays ``x, y, z (K,)`` without NaN checks."""
    n = z.shape[0]
    if n == 1:
        return np.array([float(x[0]), float(y[0]), float(z[0])], dtype=np.float64)
    pts = np.vstack((x, y, z))  # (3, K)
    mid = n // 2
    if n & 1:
        part = np.partition(pts, mid, axis=1)
        return part[:, mid].astype(np.float64)
    part = np.partition(pts, (mid - 1, mid), axis=1)
    return (0.5 * (part[:, mid - 1].astype(np.float64) + part[:, mid].astype(np.float64)))


def extract_blobs(
    class_id_img: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    conv: ConventionConfig,
    cfg: BlobConfig,
) -> list[Blob]:
    """Extract 3-D semantic blobs from one labelled depth frame.

    Parameters
    ----------
    class_id_img : np.ndarray, shape (H, W), dtype uint8
        Semantic class ID image.
    depth_m : np.ndarray, shape (H, W), dtype float32
        Depth map in **metres** (``NaN`` for invalid pixels).
    K : np.ndarray, shape (3, 3), dtype float64
        Camera intrinsic matrix.
    conv : ConventionConfig
        Discovered camera convention providing ``depth_mode``.
    cfg : BlobConfig
        Tunable parameters from ``configs/default.yaml``.

    Returns
    -------
    list[Blob]
        Extracted blobs sorted deterministically by kept class order and
        component label index.

    Paper reference: Sec. III-B (semantic blob extraction).
    """
    if class_id_img.shape != depth_m.shape:
        raise ValueError(
            f"Shape mismatch: class_id_img {class_id_img.shape} vs depth_m {depth_m.shape}"
        )
    if conv.depth_mode not in ("z", "range"):
        raise ValueError(f"depth_mode must be 'z' or 'range', got {conv.depth_mode!r}")

    H, W = depth_m.shape
    valid_depth = np.isfinite(depth_m)
    valid_depth &= depth_m > 0.0
    if cfg.max_depth_m is not None:
        valid_depth &= depth_m <= cfg.max_depth_m

    # Cached normalised ray grid avoids recomputing meshgrid/sqrt and full (H,W,3) allocations
    x_norm, y_norm, ray_len = get_ray_grid(
        H, W, float(K[0, 0]), float(K[0, 2]), float(K[1, 2]),
    )
    is_range = conv.depth_mode == "range"

    kernel = _morph_kernel(int(cfg.morph_kernel_px))
    mask_buf = np.empty((H, W), dtype=np.uint8)
    closed_buf = np.empty((H, W), dtype=np.uint8)
    can_cv_cmp = class_id_img.dtype in (np.uint8, np.int32, np.float32, np.float64)

    # Fast single-pass histogram on uint8 avoids scanning full image for absent classes
    present_counts: np.ndarray | None = None
    if class_id_img.dtype == np.uint8:
        present_counts = np.bincount(class_id_img.ravel(), minlength=256)

    blobs: list[Blob] = []
    min_px = cfg.min_blob_px
    conn = cfg.connectivity

    for cid in cfg.kept_class_ids:
        if present_counts is not None and 0 <= cid < 256 and present_counts[cid] == 0:
            continue

        if can_cv_cmp:
            cv2.compare(class_id_img, int(cid), cv2.CMP_EQ, dst=mask_buf)
        else:
            np.equal(class_id_img, cid, out=mask_buf.view(bool))
            if not np.any(mask_buf):
                continue

        # Morphological closing: dilate then erode via OpenCV C++
        cv2.morphologyEx(mask_buf, cv2.MORPH_CLOSE, kernel, dst=closed_buf)

        num_labels, cc_map, stats, _ = cv2.connectedComponentsWithStats(
            closed_buf, connectivity=conn,
        )

        for lbl in range(1, num_labels):
            area_px = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_px < min_px:
                continue

            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            y1 = y0 + bh
            x1 = x0 + bw

            px_roi = (cc_map[y0:y1, x0:x1] == lbl) & valid_depth[y0:y1, x0:x1]
            if not np.any(px_roi):
                continue

            d_vals = depth_m[y0:y1, x0:x1][px_roi]
            z_vals = (d_vals / ray_len[y0:y1, x0:x1][px_roi]).astype(np.float32) if is_range else d_vals
            x_vals = (x_norm[y0:y1, x0:x1][px_roi] * z_vals).astype(np.float32)
            y_vals = (y_norm[y0:y1, x0:x1][px_roi] * z_vals).astype(np.float32)
            centre_cam = _fast_median_3(x_vals, y_vals, z_vals)
            blobs.append(
                Blob(
                    class_id=int(cid),
                    centre_cam=centre_cam,
                    area_px=area_px,
                )
            )

    return blobs


def load_convention(path: str | bytes | object) -> ConventionConfig:
    """Load ``ConventionConfig`` from a YAML file (e.g. ``configs/conventions.yaml``).

    Parameters
    ----------
    path : str | PathLike
        Path to ``conventions.yaml``.

    Returns
    -------
    ConventionConfig
    """
    import yaml

    with open(path, "r") as fh:
        data = yaml.safe_load(fh)
    conv = data["convention"]
    P = np.asarray(conv["P"], dtype=np.float64)
    if P.shape != (3, 3):
        raise ValueError(f"Expected P shape (3, 3), got {P.shape}")
    return ConventionConfig(P=P, depth_mode=str(conv["depth_mode"]))
