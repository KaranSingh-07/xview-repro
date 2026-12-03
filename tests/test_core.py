"""
Unit tests for xview.geometry and xview.dataset.

Run with::

    pytest tests/ -v
"""
from __future__ import annotations

import numpy as np
import pytest

# Adjust path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from xview.geometry import backproject, transform_points, invert
from xview.dataset import map_classes, KEPT_CLASS_IDS, CLASS_MAP


# ===================================================================
# geometry – backproject
# ===================================================================

class TestBackproject:
    """Tests for backproject()."""

    @pytest.fixture
    def K(self) -> np.ndarray:
        """Intrinsic matrix with f=532.74, cx=640, cy=380."""
        return np.array(
            [[532.74, 0.0, 640.0],
             [0.0, 532.74, 380.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def test_principal_point_z_mode(self, K: np.ndarray) -> None:
        """Back-projecting the principal point at 10 m gives (0, 0, 10).

        The principal point (cx, cy) = (640, 380).  With depth_mode='z'
        and depth=10, the result at pixel (380, 640) should be [0, 0, 10].
        """
        H, W = 760, 1280
        depth = np.full((H, W), np.nan, dtype=np.float32)
        depth[380, 640] = 10.0

        pts = backproject(depth, K, depth_mode="z")
        p = pts[380, 640]
        np.testing.assert_allclose(p, [0.0, 0.0, 10.0], atol=1e-5)

    def test_principal_point_range_mode(self, K: np.ndarray) -> None:
        """Back-projecting principal point at 10 m with range mode.

        At the principal point the ray direction is (0, 0, 1), so
        range = z.  Result should still be [0, 0, 10].
        """
        H, W = 760, 1280
        depth = np.full((H, W), np.nan, dtype=np.float32)
        depth[380, 640] = 10.0

        pts = backproject(depth, K, depth_mode="range")
        p = pts[380, 640]
        np.testing.assert_allclose(p, [0.0, 0.0, 10.0], atol=1e-5)

    def test_off_centre_z_mode(self, K: np.ndarray) -> None:
        """Off-centre pixel produces positive x for u > cx."""
        H, W = 760, 1280
        depth = np.full((H, W), np.nan, dtype=np.float32)
        depth[380, 740] = 5.0  # u=740 > cx=640  → x > 0

        pts = backproject(depth, K, depth_mode="z")
        p = pts[380, 740]
        assert p[0] > 0, f"Expected x>0, got {p[0]}"
        assert abs(p[1]) < 1e-5, f"Expected y≈0 at cy, got {p[1]}"
        assert abs(p[2] - 5.0) < 1e-5

    def test_nan_propagation(self, K: np.ndarray) -> None:
        """NaN depth produces NaN output coordinates."""
        depth = np.full((10, 10), np.nan, dtype=np.float32)
        pts = backproject(depth, K, depth_mode="z")
        assert np.all(np.isnan(pts))

    def test_invalid_mode_raises(self, K: np.ndarray) -> None:
        depth = np.ones((10, 10), dtype=np.float32)
        with pytest.raises(ValueError, match="depth_mode"):
            backproject(depth, K, depth_mode="euclidean")


# ===================================================================
# geometry – transform inverse round trip
# ===================================================================

class TestTransformInverse:
    """Tests for transform_points and invert."""

    def test_round_trip(self) -> None:
        """T_inv @ T @ pts ≈ pts."""
        rng = np.random.default_rng(42)
        # Random rotation via QR
        A = rng.standard_normal((3, 3))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        t = rng.standard_normal(3)

        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Q
        T[:3, 3] = t
        T_inv = invert(T)

        pts = rng.standard_normal((50, 3))
        pts2 = transform_points(T, pts)
        pts3 = transform_points(T_inv, pts2)
        np.testing.assert_allclose(pts3, pts, atol=1e-10)

    def test_identity(self) -> None:
        """Identity transform leaves points unchanged."""
        pts = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
        result = transform_points(np.eye(4), pts)
        np.testing.assert_allclose(result, pts)

    def test_shape_preservation(self) -> None:
        """Output shape matches input shape for (H, W, 3)."""
        rng = np.random.default_rng(0)
        pts = rng.standard_normal((10, 20, 3))
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [1, 2, 3]
        result = transform_points(T, pts)
        assert result.shape == (10, 20, 3)


# ===================================================================
# geometry – pose parsing
# ===================================================================

class TestPoseParsing:
    """Test that SYNTHIA pose is parsed correctly."""

    def test_pose_reshape_order(self) -> None:
        """Verify Fortran-order reshape recovers known structure.

        From frame 0 Omni_F: translation = (44.388, 3.1314, 117.55).
        """
        vec = np.array([
            -0.00057973, 0.00086285, 1, 0,
            -0.11839, 0.99297, -0.00092542, 0,
            0.99297, 0.11839, 0.00047349, 0,
            44.388, 3.1314, 117.55, 1,
        ])
        M = vec.reshape(4, 4, order="F")
        # Translation should be the last column's first 3 entries
        np.testing.assert_allclose(M[:3, 3], [44.388, 3.1314, 117.55])
        # Last row should be [0, 0, 0, 1]
        np.testing.assert_allclose(M[3, :], [0, 0, 0, 1])

    def test_rotation_det_negative(self) -> None:
        """Rotation block from SYNTHIA should have det ≈ −1."""
        vec = np.array([
            -0.00057973, 0.00086285, 1, 0,
            -0.11839, 0.99297, -0.00092542, 0,
            0.99297, 0.11839, 0.00047349, 0,
            44.388, 3.1314, 117.55, 1,
        ])
        M = vec.reshape(4, 4, order="F")
        R = M[:3, :3]
        det = np.linalg.det(R)
        assert abs(det - (-1.0)) < 0.01, f"det(R) = {det}, expected ≈ −1"


# ===================================================================
# dataset – class mapping
# ===================================================================

class TestClassMapping:
    """Tests for map_classes()."""

    def test_kept_classes_mapped(self) -> None:
        """Each kept ID maps to its 0-based index."""
        for idx, cid in enumerate(KEPT_CLASS_IDS):
            assert CLASS_MAP[cid] == idx, f"CLASS_MAP[{cid}] = {CLASS_MAP[cid]}, expected {idx}"

    def test_void_classes_mapped_to_255(self) -> None:
        """Void, Sky, Pedestrian, Bicycle, Lanemarking, Traffic-light → 255."""
        for cid in [0, 1, 10, 11, 12, 15]:
            assert CLASS_MAP[cid] == 255, f"CLASS_MAP[{cid}] = {CLASS_MAP[cid]}, expected 255"

    def test_map_classes_array(self) -> None:
        """map_classes on a small array."""
        inp = np.array([[2, 0, 9], [8, 1, 3], [15, 10, 7]], dtype=np.uint8)
        out = map_classes(inp)
        expected = np.array([[0, 255, 7], [6, 255, 1], [255, 255, 5]], dtype=np.uint8)
        np.testing.assert_array_equal(out, expected)

    def test_eight_kept_classes(self) -> None:
        """Exactly 8 kept classes: Building..Traffic-sign."""
        assert KEPT_CLASS_IDS == [2, 3, 4, 5, 6, 7, 8, 9]
