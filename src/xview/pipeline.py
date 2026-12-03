"""
End-to-end X-View localisation evaluation pipeline.

Builds ``G_db`` once in the world frame, loops over query windows (with
configurable stride and optional ``max_queries`` cap), runs random-walk
descriptors, inverted-index matching, and the geometric back-end, and
computes Sec. IV-C metrics against ground-truth poses (used strictly for
building ``G_db``, relative query odometry, and final scoring).

Supports pre-extracted blob & pose caches so multi-seed evaluations and
config-driven ablations share blob extraction without altering results.

Paper reference
---------------
Sec. III & Sec. IV: Complete X-View localization pipeline.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from xview.backend import (
    BackendConfig,
    PoseEstimate,
    localize_query_stage_a,
)
from xview.blobs import Blob, BlobConfig, ConventionConfig, extract_blobs
from xview.dataset import DatasetAdapter
from xview.descriptors import DescriptorConfig, random_walk_descriptors
from xview.geometry import invert, make_convention_matrix, transform_points
from xview.graph import (
    GraphConfig,
    SemanticGraph,
    build_db_graph,
    build_query_graph,
)
from xview.matching import DbIndex, MatchingConfig, match
from xview.metrics import (
    QueryResult,
    loc_error,
    pr_curve,
    pr_curve_inliers,
    precision_at_recall,
    success_curve,
)


@dataclass
class SequenceCache:
    """Reusable per-frame blob and pose cache for fast multi-seed / ablation runs.

    Attributes
    ----------
    blobs_f : dict[int, list[Blob]]
        Extracted camera-frame blobs for database frames.
    blobs_b : dict[int, list[Blob]]
        Extracted camera-frame blobs for query frames.
    poses_f : dict[int, np.ndarray]
        Raw 4x4 poses for database frames.
    poses_b : dict[int, np.ndarray]
        Raw 4x4 poses for query frames.
    """

    blobs_f: dict[int, list[Blob]]
    blobs_b: dict[int, list[Blob]]
    poses_f: dict[int, np.ndarray]
    poses_b: dict[int, np.ndarray]


def build_sequence_cache(
    seq_F: DatasetAdapter,
    seq_B: DatasetAdapter,
    conv: ConventionConfig,
    blob_cfg: BlobConfig,
    progress_every: int = 150,
) -> SequenceCache:
    """Extract blobs and load poses once for all frames of ``seq_F`` and ``seq_B``.

    Parameters
    ----------
    seq_F : DatasetAdapter
        Database camera sequence.
    seq_B : DatasetAdapter
        Query camera sequence.
    conv : ConventionConfig
        Camera axis and depth convention.
    blob_cfg : BlobConfig
        Blob extraction configuration (use union of needed classes when running
        class-subset ablations).
    progress_every : int
        Print progress interval.

    Returns
    -------
    SequenceCache
    """
    blobs_f: dict[int, list[Blob]] = {}
    poses_f: dict[int, np.ndarray] = {}
    K_f = seq_F.K
    f_ids = seq_F.frame_ids()
    for idx, fid in enumerate(f_ids):
        cid, _ = seq_F.labels(fid)
        depth = seq_F.depth_m(fid)
        blobs_f[fid] = extract_blobs(cid, depth, K_f, conv, blob_cfg)
        poses_f[fid] = seq_F.pose(fid)
        if progress_every > 0 and (idx + 1) % progress_every == 0:
            print(f"  … cached {idx + 1}/{len(f_ids)} DB frames")

    blobs_b: dict[int, list[Blob]] = {}
    poses_b: dict[int, np.ndarray] = {}
    K_b = seq_B.K
    b_ids = seq_B.frame_ids()
    for idx, fid in enumerate(b_ids):
        cid, _ = seq_B.labels(fid)
        depth = seq_B.depth_m(fid)
        blobs_b[fid] = extract_blobs(cid, depth, K_b, conv, blob_cfg)
        poses_b[fid] = seq_B.pose(fid)
        if progress_every > 0 and (idx + 1) % progress_every == 0:
            print(f"  … cached {idx + 1}/{len(b_ids)} query frames")

    return SequenceCache(blobs_f=blobs_f, blobs_b=blobs_b, poses_f=poses_f, poses_b=poses_b)


def filter_blob_cache(
    blobs_by_frame: dict[int, list[Blob]],
    kept_class_ids: Sequence[int],
) -> dict[int, list[Blob]]:
    """Filter pre-extracted blobs to a subset of semantic classes."""
    allowed = set(int(c) for c in kept_class_ids)
    return {
        fid: [b for b in blist if b.class_id in allowed]
        for fid, blist in blobs_by_frame.items()
    }


def _build_db_graph_from_cache(
    frame_ids: list[int],
    blobs_f: dict[int, list[Blob]],
    poses_f: dict[int, np.ndarray],
    conv: ConventionConfig,
    graph_cfg: GraphConfig,
) -> SemanticGraph:
    """Build ``G_db`` in world frame from cached blobs and poses."""
    P4 = make_convention_matrix(conv.P)
    graph = SemanticGraph(graph_cfg)
    for fid in frame_ids:
        T_world_cam = poses_f[fid] @ P4
        graph.add_frame(blobs_f[fid], T_world_cam, fid)
    return graph


def _build_query_graph_from_cache(
    j: int,
    window: int,
    available_b: set[int],
    blobs_b: dict[int, list[Blob]],
    poses_b: dict[int, np.ndarray],
    conv: ConventionConfig,
    graph_cfg: GraphConfig,
) -> SemanticGraph:
    """Build ``G_q`` over ``[j - window + 1 .. j]`` from cached blobs and poses."""
    win_ids = [fid for fid in range(j - window + 1, j + 1) if fid in available_b]
    if not win_ids:
        raise ValueError(f"No available frames in query window [{j - window + 1}, {j}]")
    P4 = make_convention_matrix(conv.P)
    T_local_world = invert(poses_b[win_ids[0]] @ P4)
    graph = SemanticGraph(graph_cfg)
    for fid in win_ids:
        T_local_cam = T_local_world @ (poses_b[fid] @ P4)
        graph.add_frame(blobs_b[fid], T_local_cam, fid)
    return graph


def _preextract_blobs_for_frames(
    seq: DatasetAdapter,
    frame_ids: list[int],
    conv: ConventionConfig,
    blob_cfg: BlobConfig,
    progress_every: int = 150,
) -> tuple[dict[int, list[Blob]], dict[int, float]]:
    """Extract camera-frame blobs once and record per-frame blob extraction ms."""
    K = seq.K
    cache: dict[int, list[Blob]] = {}
    timings_ms: dict[int, float] = {}
    for idx, fid in enumerate(frame_ids):
        cid, _ = seq.labels(fid)
        depth = seq.depth_m(fid)
        t0 = time.perf_counter()
        cache[fid] = extract_blobs(cid, depth, K, conv, blob_cfg)
        timings_ms[fid] = (time.perf_counter() - t0) * 1000.0
        if progress_every > 0 and (idx + 1) % progress_every == 0:
            print(f"  … extracted blobs for {idx + 1}/{len(frame_ids)} query frames")
    return cache, timings_ms


def oracle_correspondences(
    g_q: SemanticGraph,
    g_db: SemanticGraph,
    T_world_local: np.ndarray,
    max_dist_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate oracle correspondences using ground-truth alignment (for tests only)."""
    if g_q.num_vertices == 0 or g_db.num_vertices == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    q_world = transform_points(T_world_local, g_q.pos)
    db_pos = g_db.pos
    q_cls = g_q.class_ids
    db_cls = g_db.class_ids

    out_q: list[int] = []
    out_db: list[int] = []
    for qi in range(g_q.num_vertices):
        same = np.where(db_cls == q_cls[qi])[0]
        if len(same) == 0:
            continue
        dists = np.linalg.norm(db_pos[same] - q_world[qi][None, :], axis=1)
        best = int(np.argmin(dists))
        if dists[best] <= max_dist_m:
            out_q.append(qi)
            out_db.append(int(same[best]))

    return np.asarray(out_q, dtype=np.int64), np.asarray(out_db, dtype=np.int64)


def run_evaluation(
    seq_F: DatasetAdapter,
    seq_B: DatasetAdapter,
    cfg: dict,
    conv: ConventionConfig,
    max_queries: int | None = None,
    backend_fn: Callable[
        [SemanticGraph, SemanticGraph, tuple[np.ndarray, np.ndarray], np.ndarray, BackendConfig, np.random.Generator],
        PoseEstimate,
    ] | None = None,
    oracle: bool = False,
    seq_cache: SequenceCache | None = None,
    measure_blob_time: bool = False,
) -> tuple[list[QueryResult], dict]:
    """Run full X-View localisation evaluation over query windows.

    Parameters
    ----------
    seq_F : DatasetAdapter
        Database camera sequence (world frame).
    seq_B : DatasetAdapter
        Query camera sequence (odometry only during localisation).
    cfg : dict
        Full configuration loaded from ``configs/default.yaml``.
    conv : ConventionConfig
        Camera convention loaded from ``configs/conventions.yaml``.
    max_queries : int | None
        Optional cap on number of query windows (for smoke tests).
    backend_fn : callable | None
        Optional back-end localisation callable (defaults to Stage A).
    oracle : bool
        If True, generate ground-truth correspondences instead of descriptor
        matching (for oracle verification tests only).
    seq_cache : SequenceCache | None
        Optional pre-extracted blobs and poses across both sequences.
    measure_blob_time : bool
        If True, explicitly time ``extract_blobs`` on frame ``j`` for each query
        even when ``seq_cache`` is supplied (used for Table I timing runs).

    Returns
    -------
    results : list[QueryResult]
        One record per evaluated query window.
    summary : dict
        Aggregate metrics (``pr_curve``, ``success_curve``, ``precision_at_recall``,
        timing means, and config snapshot).
    """
    blob_cfg = BlobConfig.from_dict(cfg)
    graph_cfg = GraphConfig.from_dict(cfg)
    desc_cfg = DescriptorConfig.from_dict(cfg)
    match_cfg = MatchingConfig.from_dict(cfg)
    backend_cfg = BackendConfig.from_dict(cfg)

    window = int(cfg["graph"]["query_window_frames"])
    stride = int(cfg["graph"]["query_window_stride"])
    seed = int(cfg["pipeline"]["seed"])
    eval_cfg = cfg["evaluation"]
    t_L = float(eval_cfg["loc_thresh_m"])
    d_grid = [float(d) for d in eval_cfg["distance_thresholds_m"]]
    t_c_grid = [float(t) for t in eval_cfg["t_c_grid"]]
    recall_levels = [float(r) for r in eval_cfg["recall_levels"]]

    rng_desc = np.random.default_rng(desc_cfg.seed)
    rng_backend = np.random.default_rng(seed)
    solver = backend_fn if backend_fn is not None else localize_query_stage_a

    # 1. Build G_db and DbIndex once
    t_db0 = time.perf_counter()
    if seq_cache is not None:
        kept_ids = blob_cfg.kept_class_ids
        blobs_f_filt = filter_blob_cache(seq_cache.blobs_f, kept_ids)
        g_db = _build_db_graph_from_cache(
            seq_F.frame_ids(), blobs_f_filt, seq_cache.poses_f, conv, graph_cfg,
        )
    else:
        g_db = build_db_graph(seq_F, conv, blob_cfg, graph_cfg)

    db_desc = random_walk_descriptors(
        g_db,
        n=desc_cfg.n_walks,
        m=desc_cfg.walk_length,
        rng=rng_desc,
        no_backtrack=desc_cfg.no_backtrack,
        exclude_dup=desc_cfg.exclude_dup,
        max_attempts_mult=desc_cfg.max_attempts_mult,
    )
    db_index = DbIndex.build(db_desc, encode_base=desc_cfg.encode_base)
    t_db_s = time.perf_counter() - t_db0

    # 2. Select query ending frames j (covering [j - window + 1 .. j])
    all_b_ids = seq_B.frame_ids()
    min_j = all_b_ids[0] + window - 1
    max_j = all_b_ids[-1]
    end_frames = list(range(min_j, max_j + 1, stride))
    if max_queries is not None:
        end_frames = end_frames[:max_queries]

    available_b = set(all_b_ids)
    blob_timings_ms: dict[int, float] = {}
    if seq_cache is not None:
        blobs_b_filt = filter_blob_cache(seq_cache.blobs_b, blob_cfg.kept_class_ids)
        poses_b = seq_cache.poses_b
    else:
        needed_b: set[int] = set()
        for j in end_frames:
            for fid in range(j - window + 1, j + 1):
                if fid in available_b:
                    needed_b.add(fid)
        blobs_b_filt, blob_timings_ms = _preextract_blobs_for_frames(
            seq_B, sorted(needed_b), conv, blob_cfg,
        )
        poses_b = {fid: seq_B.pose(fid) for fid in sorted(needed_b)}

    P4 = make_convention_matrix(conv.P)
    db_cls = g_db.class_ids
    K_b = seq_B.K
    results: list[QueryResult] = []

    for j in end_frames:
        # Measure single-frame blob extraction time if requested or uncached
        if measure_blob_time:
            cid_j, _ = seq_B.labels(j)
            depth_j = seq_B.depth_m(j)
            tb_blob0 = time.perf_counter()
            extract_blobs(cid_j, depth_j, K_b, conv, blob_cfg)
            t_blob_ms = (time.perf_counter() - tb_blob0) * 1000.0
        else:
            t_blob_ms = blob_timings_ms.get(j, 0.0)

        # Graph construction (local odometry frame only)
        tg0 = time.perf_counter()
        g_q = _build_query_graph_from_cache(
            j, window, available_b, blobs_b_filt, poses_b, conv, graph_cfg,
        )
        t_graph_ms = (time.perf_counter() - tg0) * 1000.0

        T_local_cam_j = g_q.frame_pose(j)
        first = j - window + 1
        T_world_first = poses_b[first] @ P4

        # Descriptors + matching (or oracle for tests)
        if oracle:
            td0 = time.perf_counter()
            t_desc_ms = (time.perf_counter() - td0) * 1000.0
            tm0 = time.perf_counter()
            q_idx, db_idx = oracle_correspondences(
                g_q, g_db, T_world_first, backend_cfg.inlier_thresh_m,
            )
            t_match_ms = (time.perf_counter() - tm0) * 1000.0
        else:
            td0 = time.perf_counter()
            q_desc = random_walk_descriptors(
                g_q,
                n=desc_cfg.n_walks,
                m=desc_cfg.walk_length,
                rng=rng_desc,
                no_backtrack=desc_cfg.no_backtrack,
                exclude_dup=desc_cfg.exclude_dup,
                max_attempts_mult=desc_cfg.max_attempts_mult,
            )
            t_desc_ms = (time.perf_counter() - td0) * 1000.0

            tm0 = time.perf_counter()
            q_idx, db_idx, _ = match(q_desc, db_index, db_cls, k=match_cfg.top_k)
            t_match_ms = (time.perf_counter() - tm0) * 1000.0

        # Back-end localisation
        tb0 = time.perf_counter()
        est = solver(
            g_q, g_db, (q_idx, db_idx), T_local_cam_j, backend_cfg, rng_backend,
        )
        t_backend_ms = (time.perf_counter() - tb0) * 1000.0
        t_total_ms = t_blob_ms + t_graph_ms + t_desc_ms + t_match_ms + t_backend_ms

        # Ground truth used ONLY for final scoring
        T_gt_db_cam_j = poses_b[j] @ P4
        err_m = loc_error(est.T_db_cam_j, T_gt_db_cam_j)

        results.append(
            QueryResult(
                j=int(j),
                error_m=err_m,
                s=float(est.s),
                n_inliers=int(est.n_inliers),
                n_q_vertices=int(g_q.num_vertices),
                n_matches=int(len(q_idx)),
                t_graph_ms=t_graph_ms,
                t_desc_ms=t_desc_ms,
                t_match_ms=t_match_ms,
                t_backend_ms=t_backend_ms,
                t_total_ms=t_total_ms,
                t_blob_ms=t_blob_ms,
            )
        )

    errors_arr = np.array([r.error_m for r in results], dtype=np.float64)
    s_arr = np.array([r.s for r in results], dtype=np.float64)
    inliers_arr = np.array([r.n_inliers for r in results], dtype=np.int64)
    accepted_arr = np.isfinite(s_arr)

    prec, rec, t_c_arr = pr_curve(errors_arr, s_arr, t_c_grid, t_L=t_L)
    if "inlier_tau_grid" in eval_cfg:
        tau_grid = np.asarray(eval_cfg["inlier_tau_grid"], dtype=np.int64)
    else:
        valid_inl = inliers_arr[accepted_arr]
        tau_grid = np.unique(valid_inl)[::-1] if valid_inl.size else np.empty(0, dtype=np.int64)
    inl_prec, inl_rec, inl_tau_arr = pr_curve_inliers(
        errors_arr, inliers_arr, s_arr, tau_grid, t_L=t_L,
    )
    inl_p_at_r = precision_at_recall(inl_prec, inl_rec, recall_levels)
    succ = success_curve(errors_arr, accepted_arr, d_grid)
    p_at_r = precision_at_recall(prec, rec, recall_levels)

    summary = {
        "n_queries": len(results),
        "db_vertices": g_db.num_vertices,
        "db_edges": g_db.num_edges,
        "db_build_s": t_db_s,
        "accepted_fraction": float(np.mean(accepted_arr)) if len(results) else 0.0,
        "t_L_m": t_L,
        "d_grid_m": d_grid,
        "success_at_d": dict(zip(d_grid, succ.tolist())),
        "t_c_grid_m": t_c_arr.tolist(),
        "precision": prec.tolist(),
        "recall": rec.tolist(),
        "recall_levels": recall_levels,
        "precision_at_recall": dict(zip(recall_levels, p_at_r.tolist())),
        "inlier_tau_grid": inl_tau_arr.tolist(),
        "inlier_precision": inl_prec.tolist(),
        "inlier_recall": inl_rec.tolist(),
        "inlier_precision_at_recall": dict(zip(recall_levels, inl_p_at_r.tolist())),
        "mean_t_blob_ms": float(np.mean([r.t_blob_ms for r in results])) if results else 0.0,
        "mean_t_graph_ms": float(np.mean([r.t_graph_ms for r in results])) if results else 0.0,
        "mean_t_desc_ms": float(np.mean([r.t_desc_ms for r in results])) if results else 0.0,
        "mean_t_match_ms": float(np.mean([r.t_match_ms for r in results])) if results else 0.0,
        "mean_t_backend_ms": float(np.mean([r.t_backend_ms for r in results])) if results else 0.0,
        "mean_t_total_ms": float(np.mean([r.t_total_ms for r in results])) if results else 0.0,
    }
    return results, summary
