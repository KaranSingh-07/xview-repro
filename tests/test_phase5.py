"""
Unit tests for Phase 5 utilities: SequenceCache equivalence, class filtering, and figure scripts.

Run with::

    pytest -p no:langsmith tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "run"))

from xview.blobs import Blob, BlobConfig, ConventionConfig
from xview.dataset import DatasetAdapter
from xview.pipeline import build_sequence_cache, filter_blob_cache, run_evaluation
import make_figs


class _SyntheticSeq(DatasetAdapter):
    """In-memory DatasetAdapter for cache equivalence testing."""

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


def test_sequence_cache_matches_uncached_evaluation() -> None:
    """run_evaluation with SequenceCache produces identical errors and s to uncached run."""
    H, W = 120, 120
    K = np.array([[200.0, 0.0, 60.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
    conv = ConventionConfig(P=np.eye(3, dtype=np.float64), depth_mode="z")

    cids, depths, poses = {}, {}, {}
    for k in range(5):
        cid = np.zeros((H, W), dtype=np.uint8)
        d = np.full((H, W), np.nan, dtype=np.float32)
        cid[15:40, 15:40] = 2
        d[15:40, 15:40] = 10.0
        cid[15:40, 80:105] = 3
        d[15:40, 80:105] = 15.0
        cid[75:100, 15:40] = 8
        d[75:100, 15:40] = 20.0
        cid[75:100, 80:105] = 9
        d[75:100, 80:105] = 12.0
        cids[k], depths[k] = cid, d
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [1.0 * k, 0.0, 1.5 * k]
        poses[k] = T

    seq = _SyntheticSeq(cids, depths, poses, K)
    cfg = {
        "blobs": {"morph_kernel_px": 4, "connectivity": 8, "min_blob_px": 50, "max_depth_m": 100.0},
        "classes": {"kept_ids": [2, 3, 8, 9]},
        "graph": {"merge_dist_m": 2.0, "edge_radius_m": 30.0, "query_window_frames": 3, "query_window_stride": 1},
        "descriptors": {
            "n_walks": 20, "walk_length": 3, "no_backtrack": True,
            "exclude_dup": True, "max_attempts_mult": 5, "encode_base": 128, "seed": 42,
        },
        "matching": {"top_k": 5},
        "backend": {"mode": "stage_a", "ransac_iters": 200, "inlier_thresh_m": 2.0, "gn_max_iters": 20, "gn_tol": 1e-6, "gn_damping": 1e-9},
        "pipeline": {"seed": 42},
        "evaluation": {"loc_thresh_m": 5.0, "distance_thresholds_m": [2.0, 5.0], "t_c_grid": [0.5, 2.0], "recall_levels": [0.2, 0.4]},
    }

    cache = build_sequence_cache(seq, seq, conv, BlobConfig.from_dict(cfg), progress_every=0)
    res_uncached, _ = run_evaluation(seq, seq, cfg, conv, seq_cache=None)
    res_cached, _ = run_evaluation(seq, seq, cfg, conv, seq_cache=cache)

    assert len(res_uncached) == len(res_cached) == 3
    for r1, r2 in zip(res_uncached, res_cached):
        assert r1.j == r2.j
        assert r1.n_inliers == r2.n_inliers
        assert r1.error_m == pytest.approx(r2.error_m, abs=1e-12)
        assert r1.s == pytest.approx(r2.s, abs=1e-12)


def test_filter_blob_cache_and_make_figs_smoke(tmp_path: Path) -> None:
    """filter_blob_cache keeps only requested classes; plot_pr_ablation renders PNG."""
    blobs = {
        0: [
            Blob(class_id=2, centre_cam=np.zeros(3), area_px=600),
            Blob(class_id=8, centre_cam=np.ones(3), area_px=600),
        ]
    }
    filtered = filter_blob_cache(blobs, [8])
    assert len(filtered[0]) == 1
    assert filtered[0][0].class_id == 8

    csv_p = tmp_path / "ab.csv"
    csv_p.write_text(
        "setting,n_queries,db_vertices,accepted_fraction,success_20m,p_at_r02,p_at_r03,p_at_r04,mean_t_total_ms,t_c_m,precision,recall\n"
        "A,10,50,1.0,0.5,0.8,0.6,0.5,100.0,1.0,0.8,0.2\n"
        "A,10,50,1.0,0.5,0.8,0.6,0.5,100.0,2.0,0.6,0.4\n",
        encoding="utf-8",
    )
    png_p = tmp_path / "ab.png"
    make_figs.plot_pr_ablation(csv_p, "Test", png_p)
    assert png_p.is_file() and png_p.stat().st_size > 1000
