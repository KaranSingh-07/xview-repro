"""
Unit tests for Phase 4 (Stage A): backend, metrics, and pipeline oracle/equivariance.

Run with::

    pytest tests/ -v
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from xview.backend import (
    BackendConfig,
    fit_rigid_umeyama,
    localize_query_stage_a,
    localize_query_stage_b,
    ransac_rigid,
    refine_gauss_newton,
)
from xview.blobs import ConventionConfig
from xview.dataset import DatasetAdapter
from xview.geometry import invert, make_convention_matrix, transform_points
from xview.metrics import (
    QueryResult,
    export_results_csv,
    is_correct,
    loc_error,
    pr_curve,
    pr_curve_inliers,
    precision_at_recall,
    success_curve,
)
from xview.pipeline import run_evaluation


# ===================================================================
# Helpers
# ===================================================================

def _make_se3(axis: np.ndarray, angle_rad: float, translation: np.ndarray) -> np.ndarray:
    """Create a proper 4x4 SE(3) rigid transform from axis-angle and translation."""
    from xview.backend import _so3_exp
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _so3_exp(axis * angle_rad)
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


class _SyntheticSeq(DatasetAdapter):
    """In-memory DatasetAdapter for end-to-end oracle tests."""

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
        return cid, np.zeros_like(cid, dtype=np.uint16)

    def pose(self, frame_id: int) -> np.ndarray:
        return self._poses[frame_id].copy()

    @property
    def K(self) -> np.ndarray:
        return self._K.copy()


# ===================================================================
# Stage A backend tests
# ===================================================================

class TestStageABackend:
    """Tests for ransac_rigid, refine_gauss_newton, and SE(3) properties."""

    def test_recover_injected_transform_with_noise_and_det_plus_one(self) -> None:
        """Noisy synthetic correspondences recover injected rigid transform with det(R)=+1."""
        rng = np.random.default_rng(123)
        N = 40
        q_pos = rng.uniform(-25.0, 25.0, size=(N, 3))
        T_true = _make_se3([0.2, 1.0, -0.3], np.deg2rad(42.0), [30.0, -5.0, 80.0])

        noise = rng.normal(0.0, 0.15, size=(N, 3))
        db_pos = transform_points(T_true, q_pos) + noise
        pairs = (np.arange(N), np.arange(N))

        cfg = BackendConfig(ransac_iters=500, inlier_thresh_m=1.0)
        T_ransac, inlier_mask, s_ransac = ransac_rigid(q_pos, db_pos, pairs, cfg, rng)

        assert abs(np.linalg.det(T_ransac[:3, :3]) - 1.0) < 1e-8
        assert inlier_mask.sum() == N
        assert s_ransac < 0.5

        T_gn, s_gn = refine_gauss_newton(q_pos, db_pos, pairs, inlier_mask, T_ransac, cfg)
        assert abs(np.linalg.det(T_gn[:3, :3]) - 1.0) < 1e-8
        assert s_gn <= s_ransac + 1e-9

        # Check recovered pose accuracy
        assert loc_error(T_gn, T_true) < 0.25
        R_err = T_gn[:3, :3].T @ T_true[:3, :3]
        angle_err = np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))
        assert np.rad2deg(angle_err) < 1.0

    def test_50_percent_outliers_rejected(self) -> None:
        """50% gross outliers are rejected and true transform is recovered."""
        rng = np.random.default_rng(7)
        N_in = 25
        N_out = 25
        N = N_in + N_out

        q_pos = rng.uniform(-20.0, 20.0, size=(N, 3))
        T_true = _make_se3([0.0, 1.0, 0.0], np.deg2rad(-65.0), [12.0, 3.0, -40.0])

        db_pos = np.zeros((N, 3), dtype=np.float64)
        db_pos[:N_in] = transform_points(T_true, q_pos[:N_in]) + rng.normal(0.0, 0.05, size=(N_in, 3))
        # Gross outliers far away
        db_pos[N_in:] = rng.uniform(200.0, 500.0, size=(N_out, 3))

        pairs = (np.arange(N), np.arange(N))
        cfg = BackendConfig(ransac_iters=1000, inlier_thresh_m=1.0)
        T_ransac, inlier_mask, s = ransac_rigid(q_pos, db_pos, pairs, cfg, rng)

        assert inlier_mask[:N_in].all()
        assert not inlier_mask[N_in:].any()
        assert s < 0.25
        assert abs(np.linalg.det(T_ransac[:3, :3]) - 1.0) < 1e-8

        T_gn, s_gn = refine_gauss_newton(q_pos, db_pos, pairs, inlier_mask, T_ransac, cfg)
        assert loc_error(T_gn, T_true) < 0.1
        assert s_gn < 0.25

    def test_gn_starts_at_umeyama_translation_for_offset_query(self) -> None:
        """refine_gauss_newton initialises t = T_init[:3, 3] so offset queries do not spike."""
        rng = np.random.default_rng(99)
        q_pos = rng.uniform(-5.0, 5.0, size=(12, 3)) + np.array([150.0, -40.0, 220.0])
        T_true = _make_se3([0.0, 1.0, 0.0], np.deg2rad(25.0), [10.0, 2.0, -30.0])
        db_pos = transform_points(T_true, q_pos)
        pairs = (np.arange(12), np.arange(12))
        mask = np.ones(12, dtype=bool)
        T_umeyama = fit_rigid_umeyama(q_pos, db_pos)

        cfg0 = BackendConfig(gn_max_iters=0)
        T_gn0, s_gn0 = refine_gauss_newton(q_pos, db_pos, pairs, mask, T_umeyama, cfg0)
        assert loc_error(T_gn0, T_true) < 1e-10
        assert s_gn0 < 1e-10

    def test_umeyama_prevents_reflection(self) -> None:
        """Even on mirrored inputs, fit_rigid_umeyama returns a proper rotation det=+1."""
        rng = np.random.default_rng(0)
        src = rng.normal(size=(10, 3))
        dst = src.copy()
        dst[:, 0] *= -1.0  # pure reflection
        T = fit_rigid_umeyama(src, dst)
        assert abs(np.linalg.det(T[:3, :3]) - 1.0) < 1e-8

    def test_fewer_than_3_pairs_returns_inf(self) -> None:
        """Fewer than 3 pairs yields s=inf and empty inlier mask."""
        q_pos = np.zeros((2, 3))
        db_pos = np.zeros((2, 3))
        cfg = BackendConfig()
        T, mask, s = ransac_rigid(q_pos, db_pos, (np.array([0, 1]), np.array([0, 1])), cfg, np.random.default_rng(0))
        assert np.isinf(s)
        assert not mask.any()
        assert np.allclose(T, np.eye(4))

    def test_equivariance_under_query_frame_rigid_transform(self) -> None:
        """Transforming the query local frame by arbitrary A leaves final DB pose unchanged."""
        rng = np.random.default_rng(42)
        N = 30
        q_pos = rng.uniform(-15.0, 15.0, size=(N, 3))
        T_db_q_true = _make_se3([0.1, 0.9, 0.2], np.deg2rad(25.0), [40.0, 2.0, 60.0])
        db_pos = transform_points(T_db_q_true, q_pos) + rng.normal(0.0, 0.05, size=(N, 3))
        T_local_cam_j = _make_se3([0.0, 1.0, 0.0], np.deg2rad(10.0), [0.0, 0.0, 12.0])
        T_gt_db_cam_j = T_db_q_true @ T_local_cam_j

        # Arbitrary rigid transform A applied to query local frame: q' = A @ q
        A = _make_se3([1.0, -0.5, 0.3], np.deg2rad(110.0), [-75.0, 18.0, 42.0])
        q_pos_prime = transform_points(A, q_pos)
        T_local_prime_cam_j = A @ T_local_cam_j

        pairs = (np.arange(N), np.arange(N))
        cfg = BackendConfig(ransac_iters=600, inlier_thresh_m=1.0)

        from xview.graph import GraphConfig, SemanticGraph
        from xview.blobs import Blob

        def _make_graph(pts: np.ndarray) -> SemanticGraph:
            g = SemanticGraph(GraphConfig(merge_dist_m=0.01, edge_radius_m=1.0))
            g._cfg = GraphConfig(merge_dist_m=0.01, edge_radius_m=-1.0)
            blobs = [Blob(class_id=2, centre_cam=p, area_px=100) for p in pts]
            g.add_frame(blobs, np.eye(4), frame_idx=0)
            return g

        g_db = _make_graph(db_pos)
        g_q = _make_graph(q_pos)
        g_qp = _make_graph(q_pos_prime)

        est1 = localize_query_stage_a(g_q, g_db, pairs, T_local_cam_j, cfg, np.random.default_rng(9))
        est2 = localize_query_stage_a(g_qp, g_db, pairs, T_local_prime_cam_j, cfg, np.random.default_rng(9))

        err1 = loc_error(est1.T_db_cam_j, T_gt_db_cam_j)
        err2 = loc_error(est2.T_db_cam_j, T_gt_db_cam_j)
        assert abs(err1 - err2) < 1e-4
        np.testing.assert_allclose(est1.T_db_cam_j, est2.T_db_cam_j, atol=1e-4)

    def test_oracle_run_near_100_percent_correct(self) -> None:
        """Oracle run (ground-truth correspondences) achieves ~100% localisation accuracy."""
        H, W = 120, 120
        K = np.array([[200.0, 0.0, 60.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
        conv = ConventionConfig(P=np.eye(3, dtype=np.float64), depth_mode="z")

        # 6 frames moving along Z with 4 non-coplanar semantic blobs at different depths/heights
        cids = {}
        depths = {}
        poses = {}
        for k in range(6):
            cid = np.zeros((H, W), dtype=np.uint8)
            d = np.full((H, W), np.nan, dtype=np.float32)

            # 4 well-separated 3D objects at distinct depths and positions
            cid[15:40, 15:40] = 2
            d[15:40, 15:40] = 10.0
            cid[15:40, 80:105] = 3
            d[15:40, 80:105] = 16.0
            cid[75:100, 15:40] = 6
            d[75:100, 15:40] = 22.0
            cid[75:100, 80:105] = 8
            d[75:100, 80:105] = 13.0

            cids[k] = cid
            depths[k] = d
            T = _make_se3([0.0, 1.0, 0.0], np.deg2rad(5.0 * k), [1.5 * k, 0.0, 2.0 * k])
            poses[k] = T

        seq = _SyntheticSeq(cids, depths, poses, K)
        cfg = {
            "blobs": {"morph_kernel_px": 4, "connectivity": 8, "min_blob_px": 50, "max_depth_m": 100.0},
            "classes": {"kept_ids": [2, 3, 6, 8]},
            "graph": {
                "merge_dist_m": 2.0,
                "edge_radius_m": 30.0,
                "query_window_frames": 3,
                "query_window_stride": 1,
            },
            "descriptors": {
                "n_walks": 20, "walk_length": 3, "no_backtrack": True,
                "exclude_dup": True, "max_attempts_mult": 5, "encode_base": 128, "seed": 42,
            },
            "matching": {"top_k": 5},
            "backend": {"mode": "stage_a", "ransac_iters": 200, "inlier_thresh_m": 2.0, "gn_max_iters": 20, "gn_tol": 1e-6, "gn_damping": 1e-9},
            "pipeline": {"seed": 42},
            "evaluation": {
                "loc_thresh_m": 1.0,
                "distance_thresholds_m": [0.5, 1.0, 5.0],
                "t_c_grid": [0.5, 1.0, 2.0],
                "recall_levels": [0.5, 1.0],
            },
        }

        results, summary = run_evaluation(seq, seq, cfg, conv, oracle=True)
        assert len(results) == 4  # frames 2, 3, 4, 5
        assert summary["success_at_d"][1.0] == pytest.approx(1.0)
        assert all(r.error_m < 0.1 for r in results)


# ===================================================================
# Metrics & CSV export tests
# ===================================================================

class TestMetrics:
    """Tests for loc_error, pr_curve, success_curve, precision_at_recall, CSV."""

    def test_pr_success_and_csv(self, tmp_path: Path) -> None:
        errors = np.array([1.0, 3.0, 25.0, 2.0])
        s = np.array([0.5, 1.5, 1.0, np.inf])

        correct = is_correct(errors, t_L=20.0)
        np.testing.assert_array_equal(correct, [True, True, False, True])

        prec, rec, grid = pr_curve(errors, s, [0.2, 1.0, 2.0], t_L=20.0)
        # t_c=0.2 -> 0 accepted -> P=1.0, R=0.0
        # t_c=1.0 -> 2 accepted (idx 0, 2), 1 correct -> P=0.5, R=0.25
        # t_c=2.0 -> 3 accepted (idx 0, 1, 2), 2 correct -> P=2/3, R=0.5
        np.testing.assert_allclose(prec, [1.0, 0.5, 2.0 / 3.0])
        np.testing.assert_allclose(rec, [0.0, 0.25, 0.5])

        p_at_r = precision_at_recall(prec, rec, [0.25, 0.5, 0.75])
        np.testing.assert_allclose(p_at_r[:2], [2.0 / 3.0, 2.0 / 3.0])
        assert np.isnan(p_at_r[2])

        succ = success_curve(errors, np.isfinite(s), [2.0, 5.0])
        # accepted=[T,T,T,F]; <=2.0 -> idx 0 only (0.25); <=5.0 -> idx 0,1 (0.50)
        np.testing.assert_allclose(succ, [0.25, 0.50])

        csv_path = tmp_path / "out.csv"
        rows = [
            QueryResult(j=29, error_m=1.0, s=0.5, n_inliers=5, n_q_vertices=10, n_matches=12,
                        t_graph_ms=1.0, t_desc_ms=2.0, t_match_ms=3.0, t_backend_ms=4.0, t_total_ms=10.0)
        ]
        export_results_csv(rows, csv_path)
        with open(csv_path, "r") as fh:
            read_rows = list(csv.DictReader(fh))
        assert len(read_rows) == 1
        assert read_rows[0]["j"] == "29"
        assert float(read_rows[0]["error_m"]) == pytest.approx(1.0)

        # Verify pr_curve_inliers: recall = TP / (TP + FN) over positives (errors <= 20 m)
        n_inl = np.array([10, 5, 8, 12], dtype=np.int64)
        # Positives: idx 0, 1, 3 -> p_total=3 (idx 3 has inf residual -> rejected)
        prec_i, rec_i, t_i = pr_curve_inliers(errors, n_inl, s, [15, 10, 8, 5], t_L=20.0)
        np.testing.assert_array_equal(t_i, [15, 10, 8, 5])
        np.testing.assert_allclose(prec_i, [1.0, 1.0, 0.5, 2.0 / 3.0])
        np.testing.assert_allclose(rec_i, [0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0])


# ===================================================================
# Stage B pose-graph back-end tests
# ===================================================================

class TestStageBBackend:
    """Tests for Stage B pose-graph optimisation with all three constraint types."""

    def test_stage_b_pose_graph_recovers_pose_with_outliers(self) -> None:
        """Stage B jointly optimises frames + vertices using matching, odometry, and obs."""
        from xview.blobs import Blob
        from xview.graph import GraphConfig, SemanticGraph

        rng = np.random.default_rng(101)

        # Ground-truth camera poses over 4 frames
        T_w_cams = [
            _make_se3([0.0, 1.0, 0.0], np.deg2rad(15.0 + 4.0 * k), [10.0 + 2.0 * k, 1.0, 20.0 + 3.0 * k])
            for k in range(4)
        ]

        # 6 well-separated 3-D landmarks in world frame
        pts_world = np.array([
            [5.0, 0.0, 25.0],
            [18.0, 2.0, 24.0],
            [8.0, -1.0, 35.0],
            [22.0, 1.0, 34.0],
            [12.0, 3.0, 28.0],
            [20.0, -2.0, 29.0],
        ], dtype=np.float64)

        g_db = SemanticGraph(GraphConfig(merge_dist_m=0.1, edge_radius_m=50.0))
        g_db.add_frame(
            [Blob(class_id=2 + i, centre_cam=pts_world[i], area_px=200) for i in range(6)],
            np.eye(4, dtype=np.float64),
            frame_idx=0,
        )

        # Build query graph in local frame of frame 0 (odometry only)
        g_q = SemanticGraph(GraphConfig(merge_dist_m=1.0, edge_radius_m=50.0))
        T_loc_w = invert(T_w_cams[0])
        for k in range(4):
            T_cam_w = invert(T_w_cams[k])
            T_loc_cam = T_loc_w @ T_w_cams[k]
            blobs_k = [
                Blob(
                    class_id=2 + i,
                    centre_cam=transform_points(T_cam_w, pts_world[i : i + 1])[0] + rng.normal(0.0, 0.02, 3),
                    area_px=200,
                )
                for i in range(6)
            ]
            g_q.add_frame(blobs_k, T_loc_cam, frame_idx=k)

        # Add 6 true matches + 4 outlier matches
        q_idx = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3], dtype=np.int64)
        db_idx = np.array([0, 1, 2, 3, 4, 5, 5, 4, 0, 1], dtype=np.int64)

        cfg = BackendConfig(mode="stage_b", ransac_iters=400, inlier_thresh_m=1.0)
        est = localize_query_stage_b(
            g_q, g_db, (q_idx, db_idx), g_q.frame_pose(3), cfg, np.random.default_rng(7),
        )

        assert abs(np.linalg.det(est.T_db_cam_j[:3, :3]) - 1.0) < 1e-8
        assert est.n_inliers == 6
        assert np.isfinite(est.s) and est.s < 0.2
        assert loc_error(est.T_db_cam_j, T_w_cams[3]) < 0.25
