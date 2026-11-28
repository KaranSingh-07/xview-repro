"""
Unit tests for Phase 2: xview.blobs and xview.graph.

Run with::

    pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from xview.blobs import Blob, BlobConfig, ConventionConfig, extract_blobs
from xview.dataset import DatasetAdapter
from xview.geometry import make_convention_matrix
from xview.graph import GraphConfig, SemanticGraph, build_db_graph, build_query_graph


# ===================================================================
# Helpers / synthetic fixtures
# ===================================================================

def _make_K(f: float = 500.0, cx: float = 100.0, cy: float = 100.0) -> np.ndarray:
    """Create a simple 3x3 intrinsic matrix."""
    return np.array(
        [[f, 0.0, cx],
         [0.0, f, cy],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _make_conv() -> ConventionConfig:
    """Standard identity convention for synthetic tests."""
    return ConventionConfig(P=np.eye(3, dtype=np.float64), depth_mode="z")


def _make_blob_cfg(
    kept: tuple[int, ...] = (2, 8),
    min_blob_px: int = 20,
    max_depth_m: float | None = 100.0,
) -> BlobConfig:
    """Create a BlobConfig for synthetic tests."""
    return BlobConfig(
        kept_class_ids=kept,
        morph_kernel_px=4,
        connectivity=8,
        min_blob_px=min_blob_px,
        max_depth_m=max_depth_m,
    )


class _SyntheticSeq(DatasetAdapter):
    """Minimal in-memory DatasetAdapter for testing graph builders."""

    def __init__(
        self,
        class_imgs: dict[int, np.ndarray],
        depths: dict[int, np.ndarray],
        poses: dict[int, np.ndarray],
        K: np.ndarray,
    ) -> None:
        self._class_imgs = class_imgs
        self._depths = depths
        self._poses = poses
        self._K = K.copy()
        self._ids = sorted(class_imgs.keys())

    def frame_ids(self) -> list[int]:
        return list(self._ids)

    def depth_m(self, frame_id: int) -> np.ndarray:
        return self._depths[frame_id].copy()

    def labels(self, frame_id: int) -> Tuple[np.ndarray, np.ndarray]:
        cid = self._class_imgs[frame_id].copy()
        inst = np.zeros_like(cid, dtype=np.uint16)
        return cid, inst

    def pose(self, frame_id: int) -> np.ndarray:
        return self._poses[frame_id].copy()

    @property
    def K(self) -> np.ndarray:
        return self._K.copy()


# ===================================================================
# blobs – extract_blobs
# ===================================================================

class TestExtractBlobs:
    """Tests for extract_blobs()."""

    def test_synthetic_blobs_centres_and_area_filter(self) -> None:
        """Large blobs are extracted with expected 3-D median centres; tiny ones dropped."""
        H, W = 200, 200
        K = _make_K(f=500.0, cx=100.0, cy=100.0)
        conv = _make_conv()
        cfg = _make_blob_cfg(kept=(2, 8), min_blob_px=50, max_depth_m=100.0)

        cid = np.zeros((H, W), dtype=np.uint8)
        depth = np.full((H, W), np.nan, dtype=np.float32)

        # Class 2 blob centred at principal point (u=100, v=100), 21x21 = 441 px, z=10 m
        cid[90:111, 90:111] = 2
        depth[90:111, 90:111] = 10.0

        # Class 8 blob centred at (u=150, v=100), 11x11 = 121 px, z=20 m
        # Expected x = (150 - 100) / 500 * 20 = 2.0 m, y = 0.0 m, z = 20.0 m
        cid[95:106, 145:156] = 8
        depth[95:106, 145:156] = 20.0

        # Tiny class 2 blob (3x3 = 9 px < min_blob_px=50) -> must be dropped
        cid[10:13, 10:13] = 2
        depth[10:13, 10:13] = 5.0

        # Non-kept class 1 (Sky) -> must be ignored
        cid[20:60, 20:60] = 1
        depth[20:60, 20:60] = 50.0

        blobs = extract_blobs(cid, depth, K, conv, cfg)
        assert len(blobs) == 2

        b_cls2 = [b for b in blobs if b.class_id == 2]
        b_cls8 = [b for b in blobs if b.class_id == 8]
        assert len(b_cls2) == 1
        assert len(b_cls8) == 1

        # 4x4 even elliptical kernel shifts a sharp square by <=1 px, so allow 1-px tolerance
        np.testing.assert_allclose(b_cls2[0].centre_cam, [0.0, 0.0, 10.0], atol=0.03)
        assert b_cls2[0].area_px >= 400

        np.testing.assert_allclose(b_cls8[0].centre_cam, [2.0, 0.0, 20.0], atol=0.05)
        assert b_cls8[0].area_px >= 100

    def test_morphological_closing_bridges_small_gap(self) -> None:
        """Two patches separated by a 2 px gap merge under 4 px dilate-then-erode."""
        H, W = 200, 200
        K = _make_K()
        conv = _make_conv()
        cfg = _make_blob_cfg(kept=(2,), min_blob_px=50)

        cid = np.zeros((H, W), dtype=np.uint8)
        depth = np.full((H, W), 10.0, dtype=np.float32)

        # Two 10x10 blocks separated by a 2-pixel gap in x (cols 90..99 and 102..111)
        cid[95:105, 90:100] = 2
        cid[95:105, 102:112] = 2

        blobs = extract_blobs(cid, depth, K, conv, cfg)
        assert len(blobs) == 1

    def test_max_depth_m_filters_far_pixels(self) -> None:
        """Blobs entirely beyond max_depth_m are skipped."""
        H, W = 200, 200
        K = _make_K()
        conv = _make_conv()
        cfg = _make_blob_cfg(kept=(2,), min_blob_px=20, max_depth_m=30.0)

        cid = np.zeros((H, W), dtype=np.uint8)
        depth = np.full((H, W), np.nan, dtype=np.float32)

        cid[50:70, 50:70] = 2
        depth[50:70, 50:70] = 50.0  # > max_depth_m=30.0

        blobs = extract_blobs(cid, depth, K, conv, cfg)
        assert len(blobs) == 0


# ===================================================================
# graph – SemanticGraph & builders
# ===================================================================

class TestSemanticGraph:
    """Tests for SemanticGraph merge rules, edges, and builders."""

    def test_identical_frames_create_no_new_vertices(self) -> None:
        """Adding two identical frames produces zero new vertices on the second frame."""
        cfg = GraphConfig(merge_dist_m=2.0, edge_radius_m=10.0)
        g = SemanticGraph(cfg)

        blobs = [
            Blob(class_id=2, centre_cam=np.array([0.0, 0.0, 5.0]), area_px=100),
            Blob(class_id=8, centre_cam=np.array([3.0, 0.0, 5.0]), area_px=80),
        ]
        T = np.eye(4, dtype=np.float64)

        vids0 = g.add_frame(blobs, T, frame_idx=0)
        assert g.num_vertices == 2
        assert vids0 == [0, 1]

        vids1 = g.add_frame(blobs, T, frame_idx=1)
        assert g.num_vertices == 2
        assert vids1 == [0, 1]
        np.testing.assert_array_equal(g.first_frame, [0, 0])
        assert len(g.observations) == 4
        assert [obs.frame_idx for obs in g.observations] == [0, 0, 1, 1]

    def test_shift_within_vs_beyond_merge_distance(self) -> None:
        """Shift <= merge_dist_m reuses vertex and keeps first pos; > merge_dist_m creates new."""
        cfg = GraphConfig(merge_dist_m=2.0, edge_radius_m=15.0)
        g = SemanticGraph(cfg)

        blobs = [Blob(class_id=2, centre_cam=np.array([0.0, 0.0, 5.0]), area_px=100)]

        # Frame 0 at origin
        g.add_frame(blobs, np.eye(4, dtype=np.float64), frame_idx=0)
        assert g.num_vertices == 1
        np.testing.assert_allclose(g.pos[0], [0.0, 0.0, 5.0])

        # Frame 1 shifted by 1.5 m (<= 2.0 m) -> reuses vertex 0, keeps first pos [0,0,5]
        T1 = np.eye(4, dtype=np.float64)
        T1[0, 3] = 1.5
        vids1 = g.add_frame(blobs, T1, frame_idx=1)
        assert g.num_vertices == 1
        assert vids1 == [0]
        np.testing.assert_allclose(g.pos[0], [0.0, 0.0, 5.0])

        # Frame 2 shifted by 2.5 m (> 2.0 m from [0,0,5]) -> creates vertex 1
        T2 = np.eye(4, dtype=np.float64)
        T2[0, 3] = 2.5
        vids2 = g.add_frame(blobs, T2, frame_idx=2)
        assert g.num_vertices == 2
        assert vids2 == [1]
        np.testing.assert_array_equal(g.first_frame, [0, 2])
        np.testing.assert_allclose(g.pos[1], [2.5, 0.0, 5.0])

    def test_classes_never_merge_across(self) -> None:
        """Two blobs at identical 3-D positions with different classes never merge."""
        cfg = GraphConfig(merge_dist_m=10.0, edge_radius_m=10.0)
        g = SemanticGraph(cfg)

        blobs = [
            Blob(class_id=2, centre_cam=np.array([1.0, 2.0, 5.0]), area_px=100),
            Blob(class_id=8, centre_cam=np.array([1.0, 2.0, 5.0]), area_px=100),
        ]
        vids = g.add_frame(blobs, np.eye(4, dtype=np.float64), frame_idx=0)
        assert g.num_vertices == 2
        assert vids == [0, 1]
        np.testing.assert_array_equal(g.class_ids, [2, 8])

    def test_edges_intra_and_previous_frame_only(self) -> None:
        """Edges connect within edge_radius_m for current frame and previous frame only."""
        cfg = GraphConfig(merge_dist_m=0.5, edge_radius_m=5.0)
        g = SemanticGraph(cfg)
        T = np.eye(4, dtype=np.float64)

        # Frame 0: v0 at (0,0,0), v1 at (10,0,0) -> distance 10 > 5 (no edge)
        g.add_frame(
            [
                Blob(class_id=2, centre_cam=np.array([0.0, 0.0, 0.0]), area_px=100),
                Blob(class_id=3, centre_cam=np.array([10.0, 0.0, 0.0]), area_px=100),
            ],
            T,
            frame_idx=0,
        )
        assert g.neighbors == [[], []]

        # Frame 1: v2 at (3,0,0) -> within 5m of v0 (dist 3), >5m from v1 (dist 7)
        g.add_frame(
            [Blob(class_id=4, centre_cam=np.array([3.0, 0.0, 0.0]), area_px=100)],
            T,
            frame_idx=1,
        )
        assert g.neighbors == [[2], [], [0]]

        # Frame 2: v3 at (1.0,0,0) -> within 5m of prev-frame v2 (dist 2),
        # NOT connected directly to frame-0 v0 because v0 was not in frame 1!
        g.add_frame(
            [Blob(class_id=5, centre_cam=np.array([1.0, 0.0, 0.0]), area_px=100)],
            T,
            frame_idx=2,
        )
        assert g.neighbors == [[2], [], [0, 3], [2]]

    def test_determinism_and_query_local_frame_invariance(self) -> None:
        """Repeated runs are identical; build_query_graph is invariant to global world offset."""
        H, W = 120, 120
        K = _make_K(f=200.0, cx=60.0, cy=60.0)
        conv = _make_conv()
        blob_cfg = _make_blob_cfg(kept=(2, 8), min_blob_px=20)
        graph_cfg = GraphConfig(merge_dist_m=2.0, edge_radius_m=15.0)

        cid0 = np.zeros((H, W), dtype=np.uint8)
        cid0[45:75, 45:75] = 2
        d0 = np.full((H, W), 10.0, dtype=np.float32)

        cid1 = np.zeros((H, W), dtype=np.uint8)
        cid1[45:75, 45:75] = 2
        cid1[10:30, 80:100] = 8
        d1 = np.full((H, W), 10.0, dtype=np.float32)

        # Base poses (frame 1 moves +3 m along x)
        p0 = np.eye(4, dtype=np.float64)
        p1 = np.eye(4, dtype=np.float64)
        p1[0, 3] = 3.0

        seq_a = _SyntheticSeq({0: cid0, 1: cid1}, {0: d0, 1: d1}, {0: p0, 1: p1}, K)

        # Arbitrary global rigid transform applied to all poses -> query graph must be identical
        theta = np.deg2rad(37.0)
        T_offset = np.eye(4, dtype=np.float64)
        T_offset[:3, :3] = [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
        T_offset[:3, 3] = [500.0, -20.0, 1200.0]
        seq_b = _SyntheticSeq(
            {0: cid0, 1: cid1},
            {0: d0, 1: d1},
            {0: T_offset @ p0, 1: T_offset @ p1},
            K,
        )

        gq1 = build_query_graph(seq_a, 1, 2, conv, blob_cfg, graph_cfg)
        gq2 = build_query_graph(seq_a, 1, 2, conv, blob_cfg, graph_cfg)
        gq_offset = build_query_graph(seq_b, 1, 2, conv, blob_cfg, graph_cfg)

        np.testing.assert_array_equal(gq1.class_ids, gq2.class_ids)
        np.testing.assert_allclose(gq1.pos, gq2.pos, atol=1e-12)
        np.testing.assert_array_equal(gq1.first_frame, gq2.first_frame)
        assert gq1.neighbors == gq2.neighbors

        # Global offset invariance (relative odometry only)
        np.testing.assert_array_equal(gq1.class_ids, gq_offset.class_ids)
        np.testing.assert_allclose(gq1.pos, gq_offset.pos, atol=1e-10)
        assert gq1.neighbors == gq_offset.neighbors

        # World-frame DB graph moves with T_offset
        gdb_a = build_db_graph(seq_a, conv, blob_cfg, graph_cfg)
        gdb_b = build_db_graph(seq_b, conv, blob_cfg, graph_cfg)
        assert gdb_a.num_vertices == gq1.num_vertices
        assert not np.allclose(gdb_a.pos, gdb_b.pos)

    def test_query_window_covers_j_minus_window_plus_1_to_j(self) -> None:
        """build_query_graph(seq, j, window) covers [j - window + 1 .. j] ending at j."""
        H, W = 120, 120
        K = _make_K(f=200.0, cx=60.0, cy=60.0)
        conv = _make_conv()
        blob_cfg = _make_blob_cfg(kept=(2, 8), min_blob_px=20)
        graph_cfg = GraphConfig(merge_dist_m=1.0, edge_radius_m=20.0)

        # Frame 0: class 2 only; Frame 1: empty; Frame 2: class 8 only; Frame 3: class 2
        cid0 = np.zeros((H, W), dtype=np.uint8)
        cid0[45:75, 45:75] = 2
        cid1 = np.zeros((H, W), dtype=np.uint8)
        cid2 = np.zeros((H, W), dtype=np.uint8)
        cid2[45:75, 45:75] = 8
        cid3 = np.zeros((H, W), dtype=np.uint8)
        cid3[45:75, 45:75] = 2

        d = np.full((H, W), 10.0, dtype=np.float32)
        poses = {i: np.eye(4, dtype=np.float64) for i in range(4)}
        poses[2][0, 3] = 5.0  # frame 2 shifted +5m from frame 1 (which is at 0)

        seq = _SyntheticSeq(
            {0: cid0, 1: cid1, 2: cid2, 3: cid3},
            {0: d, 1: d, 2: d, 3: d},
            poses,
            K,
        )

        # j=2, window=2 -> frames [1, 2], NOT [2, 3]
        gq = build_query_graph(seq, j=2, window=2, conv=conv, blob_cfg=blob_cfg, graph_cfg=graph_cfg)
        assert gq.num_vertices == 1
        np.testing.assert_array_equal(gq.class_ids, [8])
        np.testing.assert_array_equal(gq.first_frame, [2])
        # Local frame is frame 1 (origin), so frame 2 blob has x = +5.0 m
        np.testing.assert_allclose(gq.pos[0], [5.0, 0.0, 10.0], atol=0.05)
