"""
Geometric primitives for X-View reproduction.

All functions operate in a camera frame with:
  x → right, y → down, z → forward.

Naming convention: ``T_a_b`` means the transform that maps points
expressed in frame **b** into frame **a**.

Paper reference
---------------
Sec III-A: back-projection of labelled depth images.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def get_ray_grid(
    height: int,
    width: int,
    f: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached normalised camera-ray grids ``(x_norm, y_norm, ray_len)``."""
    u = np.arange(width, dtype=np.float32)
    v = np.arange(height, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    x_norm = (uu - cx) / f
    y_norm = (vv - cy) / f
    ray_len = np.sqrt(x_norm ** 2 + y_norm ** 2 + 1.0)
    x_norm.setflags(write=False)
    y_norm.setflags(write=False)
    ray_len.setflags(write=False)
    return x_norm, y_norm, ray_len


def backproject(
    depth_m: np.ndarray,
    K: np.ndarray,
    depth_mode: str = "z",
) -> np.ndarray:
    """Back-project a depth map to 3-D camera-frame points.

    Camera frame convention: x right, y down, z forward.

    Parameters
    ----------
    depth_m : np.ndarray, shape (H, W), dtype float32
        Depth in **metres**.  NaN pixels are kept as NaN in the output.
    K : np.ndarray, shape (3, 3), dtype float64
        Camera intrinsic matrix ``[[f, 0, cx], [0, f, cy], [0, 0, 1]]``.
    depth_mode : ``"z"`` | ``"range"``
        * ``"z"``    – depth value *is* the z-coordinate.
        * ``"range"`` – depth value is the Euclidean distance along the ray.

    Returns
    -------
    np.ndarray, shape (H, W, 3), dtype float32
        3-D points ``[x, y, z]`` in the camera frame.

    Paper reference: Sec III-A (back-projection).
    """
    if depth_mode not in ("z", "range"):
        raise ValueError(f"depth_mode must be 'z' or 'range', got {depth_mode!r}")

    H, W = depth_m.shape
    x_norm, y_norm, ray_len = get_ray_grid(H, W, float(K[0, 0]), float(K[0, 2]), float(K[1, 2]))

    if depth_mode == "z":
        z = depth_m
    else:
        z = depth_m / ray_len

    pts = np.empty((H, W, 3), dtype=z.dtype)
    np.multiply(x_norm, z, out=pts[..., 0])
    np.multiply(y_norm, z, out=pts[..., 1])
    pts[..., 2] = z
    return pts


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a rigid-body transform to 3-D points.

    Parameters
    ----------
    T : np.ndarray, shape (4, 4), dtype float64
        Homogeneous transformation ``T_a_b`` (maps b → a).
    pts : np.ndarray, shape (*, 3), dtype float32 or float64
        Points expressed in frame **b**.

    Returns
    -------
    np.ndarray, same shape as *pts*, dtype float64
        Points expressed in frame **a**: ``R @ p + t``.
    """
    original_shape = pts.shape
    flat = pts.reshape(-1, 3).astype(np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    transformed = (R @ flat.T).T + t  # (N, 3)
    return transformed.reshape(original_shape)


def invert(T: np.ndarray) -> np.ndarray:
    """Invert a 4×4 homogeneous transform.

    For a rigid-body transform ``T = [R|t; 0 1]``:
        ``T_inv = [R^T | -R^T t; 0 1]``

    Parameters
    ----------
    T : np.ndarray, shape (4, 4), dtype float64

    Returns
    -------
    np.ndarray, shape (4, 4), dtype float64
    """
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def make_convention_matrix(P: np.ndarray) -> np.ndarray:
    """Build the 4×4 block-diagonal ``blkdiag(P, 1)`` matrix.

    Parameters
    ----------
    P : np.ndarray, shape (3, 3)
        Signed permutation matrix for the camera-axis convention fix.

    Returns
    -------
    np.ndarray, shape (4, 4), dtype float64
    """
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = P
    return M


def project_points(
    pts_cam: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3-D camera-frame points onto the image plane.

    Parameters
    ----------
    pts_cam : np.ndarray, shape (N, 3), dtype float
        Points in the camera frame (x right, y down, z forward).
    K : np.ndarray, shape (3, 3), dtype float64

    Returns
    -------
    uv : np.ndarray, shape (N, 2), dtype float64
        Pixel coordinates ``(u, v)``.
    z : np.ndarray, shape (N,), dtype float64
        Depth (z-coordinate) of each point.
    """
    f = K[0, 0]
    cx = K[0, 2]
    cy = K[1, 2]
    x, y, z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
    u = f * x / z + cx
    v = f * y / z + cy
    return np.stack([u, v], axis=-1), z
