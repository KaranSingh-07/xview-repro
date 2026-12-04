#!/usr/bin/env python
"""Benchmark single-threaded per-stage latencies for X-View localization (Task 4).

Must be run with ``OMP_NUM_THREADS=1``, ``MKL_NUM_THREADS=1``,
``OPENBLAS_NUM_THREADS=1`` (the script asserts/records these env vars).

Exact Timer Coverage
--------------------
Raw frames ``(class_id_img, depth_m, pose)`` for the 3 warm-up windows and
30 fixed benchmark windows (persisted in ``reports/audit/bench_windows.json``)
are preloaded into memory BEFORE timing so disk PNG/txt I/O is excluded:

* **(a) ``blob_single_frame_ms``**:
  Covers ``extract_blobs(cid_j, depth_j, K_b, conv, blob_cfg)`` for the single
  ending frame ``j`` of each benchmark window (includes ``backproject``,
  morphological closing, connected components, area filter, 3D median).
* **(b1) ``gq_recomputed_30f_ms``**:
  Variant 1 (blobs recomputed for all 30 frames): covers computing
  ``extract_blobs(cid_k, depth_k, K_b, conv, blob_cfg)`` for every frame
  ``k in [j - window + 1 .. j]`` AND constructing ``SemanticGraph(graph_cfg)``
  by calling ``g_q.add_frame(blobs_k, T_local_cam_k, k)`` for all 30 frames.
* **(b2) ``gq_cached_30f_ms``**:
  Variant 2 (blobs cached per frame): covers ONLY ``SemanticGraph(graph_cfg)``
  and calling ``g_q.add_frame(cached_blobs_k, T_local_cam_k, k)`` for all 30
  frames (using pre-extracted blobs cached before the timer starts).
* **(c) ``desc_gen_ms``**:
  Covers ``random_walk_descriptors(g_q, n=desc_cfg.n_walks, m=desc_cfg.walk_length,
  rng=rng_desc, no_backtrack=desc_cfg.no_backtrack, exclude_dup=desc_cfg.exclude_dup,
  max_attempts_mult=desc_cfg.max_attempts_mult)``.
* **(d) ``match_ms``**:
  Covers ``match(q_desc, db_index, db_cls, k=match_cfg.top_k)`` (includes
  ``encode_rows`` on query descriptors and inverted-index lookup/ranking).
* **(e) ``backend_stage_a_ms``**:
  Covers ``localize_query_stage_a(g_q, g_db, (q_idx, db_idx), T_local_cam_j,
  backend_cfg, rng_backend)`` (includes ``ransac_rigid`` + ``refine_gauss_newton``).
* **``total_cached_incremental_ms``**:
  Sum ``(a) + (b2) + (c) + (d) + (e)`` (incremental single-frame blob + cached
  30-frame graph + descriptor + matching + Stage A back-end).
* **``total_recomputed_window_ms``**:
  Sum ``(b1) + (c) + (d) + (e)`` (full 30-frame blob recomputation + graph +
  descriptor + matching + Stage A back-end).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.backend import (  # noqa: E402
    BackendConfig,
    localize_query_stage_a,
    pose_graph_optimize,
    ransac_rigid,
)
from xview.blobs import Blob, BlobConfig, ConventionConfig, extract_blobs, load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.descriptors import DescriptorConfig, random_walk_descriptors  # noqa: E402
from xview.geometry import backproject, invert, make_convention_matrix  # noqa: E402
from xview.graph import GraphConfig, SemanticGraph, build_db_graph  # noqa: E402
from xview.matching import DbIndex, MatchingConfig, match  # noqa: E402
from xview.pipeline import _build_db_graph_from_cache, filter_blob_cache  # noqa: E402


class _TimedSemanticGraph(SemanticGraph):
    """Benchmark wrapper around ``SemanticGraph`` recording merging & edge sub-timers."""

    def __init__(self, cfg: GraphConfig) -> None:
        super().__init__(cfg)
        self.t_merging_ms = 0.0
        self.t_edges_ms = 0.0

    def _find_or_create_vertex(self, class_id: int, p_ref: np.ndarray, frame_idx: int) -> int:
        t0 = time.perf_counter()
        res = super()._find_or_create_vertex(class_id, p_ref, frame_idx)
        self.t_merging_ms += (time.perf_counter() - t0) * 1000.0
        return res

    def _add_edges_for_frame(self, cur_vids: list[int], prev_vids: list[int]) -> None:
        t0 = time.perf_counter()
        super()._add_edges_for_frame(cur_vids, prev_vids)
        self.t_edges_ms += (time.perf_counter() - t0) * 1000.0


def _extract_blobs_subtimed(
    class_id_img: np.ndarray,
    depth_m: np.ndarray,
    K: np.ndarray,
    conv: ConventionConfig,
    cfg: BlobConfig,
) -> tuple[list[Blob], dict[str, float]]:
    """Mirror ``xview.blobs.extract_blobs`` identically with 4 fine sub-timers."""
    tb0 = time.perf_counter()
    valid_depth = np.isfinite(depth_m) & (depth_m > 0.0)
    if cfg.max_depth_m is not None:
        valid_depth &= depth_m <= cfg.max_depth_m
    pts_cam = backproject(depth_m, K, conv.depth_mode)
    t_backproject_ms = (time.perf_counter() - tb0) * 1000.0

    ksize = int(cfg.morph_kernel_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    t_morph_ms = 0.0
    t_cc_ms = 0.0
    t_med_ms = 0.0
    blobs: list[Blob] = []

    for cid in cfg.kept_class_ids:
        tm0 = time.perf_counter()
        mask = (class_id_img == cid).astype(np.uint8)
        if not np.any(mask):
            t_morph_ms += (time.perf_counter() - tm0) * 1000.0
            continue
        dilated = cv2.dilate(mask, kernel)
        closed = cv2.erode(dilated, kernel)
        t_morph_ms += (time.perf_counter() - tm0) * 1000.0

        tc0 = time.perf_counter()
        num_labels, cc_map, stats, _ = cv2.connectedComponentsWithStats(
            closed, connectivity=cfg.connectivity,
        )
        t_cc_ms += (time.perf_counter() - tc0) * 1000.0

        td0 = time.perf_counter()
        for lbl in range(1, num_labels):
            area_px = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_px < cfg.min_blob_px:
                continue
            px_mask = (cc_map == lbl) & valid_depth
            if not np.any(px_mask):
                continue
            centre_cam = np.median(pts_cam[px_mask], axis=0).astype(np.float64)
            blobs.append(Blob(class_id=int(cid), centre_cam=centre_cam, area_px=area_px))
        t_med_ms += (time.perf_counter() - td0) * 1000.0

    sub = {
        "blob_sub_backproject_ms": t_backproject_ms,
        "blob_sub_morphology_ms": t_morph_ms,
        "blob_sub_connected_components_ms": t_cc_ms,
        "blob_sub_medians_ms": t_med_ms,
        "blob_sub_sum_ms": t_backproject_ms + t_morph_ms + t_cc_ms + t_med_ms,
    }
    return blobs, sub


def _get_cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                text=True,
                timeout=10,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine() or "unknown"


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _load_or_create_windows(
    win_json: Path,
    min_j: int,
    max_j: int,
    n_bench: int = 30,
    n_warmup: int = 3,
) -> tuple[list[int], list[int]]:
    if win_json.is_file():
        obj = json.loads(win_json.read_text(encoding="utf-8"))
        return [int(x) for x in obj["warmup_windows_j"]], [int(x) for x in obj["bench_windows_j"]]

    bench_j = [int(x) for x in np.linspace(min_j, max_j, n_bench, dtype=int).tolist()]
    bench_set = set(bench_j)
    # Pick 3 deterministic warm-up windows not in bench_j if possible
    warmup_j: list[int] = []
    for cand in range(min_j, max_j + 1):
        if cand not in bench_set:
            warmup_j.append(int(cand))
            if len(warmup_j) == n_warmup:
                break
    while len(warmup_j) < n_warmup:
        warmup_j.append(bench_j[len(warmup_j)])

    win_json.parent.mkdir(parents=True, exist_ok=True)
    win_json.write_text(
        json.dumps(
            {
                "window_frames": 30,
                "min_j": int(min_j),
                "max_j": int(max_j),
                "warmup_windows_j": warmup_j,
                "bench_windows_j": bench_j,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return warmup_j, bench_j


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark per-stage timings (single-threaded)")
    parser.add_argument("--config", type=str, default=str(_REPO / "configs" / "default.yaml"))
    parser.add_argument("--conventions", type=str, default=str(_REPO / "configs" / "conventions.yaml"))
    parser.add_argument("--root", type=str, default=str(_REPO / "data" / "synthia" / "SYNTHIA-SEQS-04-SUMMER"))
    parser.add_argument("--out-dir", type=str, default=str(_REPO / "results" / "timing"))
    parser.add_argument("--windows", type=str, default=str(_REPO / "results" / "reference" / "bench_windows.json"))
    parser.add_argument("--out-prefix", type=str, default="timing_baseline")
    parser.add_argument("--include-stage-b", action="store_true", help="Also benchmark Stage B pose-graph backend")
    parser.add_argument("--subtimers", action="store_true", help="Record extract_blobs, G_q sub-timers and combined blob+G_q")
    parser.add_argument("--skip-recomputed", action="store_true", help="Skip 30f recomputed (b1) loop to isolate fast incremental timing")
    parser.add_argument("--pin-cpu", type=int, default=None, help="Optional Windows CPU core index to pin process affinity")
    args = parser.parse_args()

    if args.pin_cpu is not None and platform.system() == "Windows":
        try:
            import ctypes
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetProcessAffinityMask(handle, 1 << int(args.pin_cpu))
        except Exception:
            pass

    # Enforce/verify single-thread BLAS/OMP env vars
    thread_env = {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    if any(v != "1" for v in thread_env.values()):
        raise RuntimeError(
            f"Run with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; got {thread_env}"
        )

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(args.conventions)

    blob_cfg = BlobConfig.from_dict(cfg)
    graph_cfg = GraphConfig.from_dict(cfg)
    desc_cfg = DescriptorConfig.from_dict(cfg)
    match_cfg = MatchingConfig.from_dict(cfg)
    backend_cfg = BackendConfig.from_dict(cfg)

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_f = SynthiaSeq(root, cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(root, cfg["pipeline"]["query_camera"])
    window = int(cfg["graph"]["query_window_frames"])
    b_ids = seq_b.frame_ids()
    min_j = b_ids[0] + window - 1
    max_j = b_ids[-1]

    warmup_j, bench_j = _load_or_create_windows(Path(args.windows), min_j, max_j)

    # Build DB graph + index once before query benchmarking (and reuse cached blobs if available)
    rng_desc = np.random.default_rng(desc_cfg.seed)
    rng_back = np.random.default_rng(int(cfg["pipeline"]["seed"]))
    K_b = seq_b.K
    P4 = make_convention_matrix(conv.P)
    needed_fids: set[int] = set()
    for j in warmup_j + bench_j:
        for fid in range(j - window + 1, j + 1):
            needed_fids.add(fid)

    cached_blobs: dict[int, list[Blob]] = {}
    poses_b: dict[int, np.ndarray] = {}
    cache_pkl = _REPO / "reports" / ".seq_cache.pkl"
    if cache_pkl.is_file():
        with open(cache_pkl, "rb") as fh:
            sc = pickle.load(fh)
        g_db = _build_db_graph_from_cache(
            seq_f.frame_ids(),
            filter_blob_cache(sc.blobs_f, blob_cfg.kept_class_ids),
            sc.poses_f,
            conv,
            graph_cfg,
        )
        b_filt = filter_blob_cache(sc.blobs_b, blob_cfg.kept_class_ids)
        for fid in sorted(needed_fids):
            cached_blobs[fid] = b_filt[fid]
            poses_b[fid] = sc.poses_b[fid]
        del sc, b_filt
        gc.collect()
    else:
        g_db = build_db_graph(seq_f, conv, blob_cfg, graph_cfg)
        for fid in sorted(needed_fids):
            cid, _ = seq_b.labels(fid)
            dep = seq_b.depth_m(fid)
            cached_blobs[fid] = extract_blobs(cid, dep, K_b, conv, blob_cfg)
            poses_b[fid] = seq_b.pose(fid)

    db_desc = random_walk_descriptors(
        g_db,
        desc_cfg.n_walks,
        desc_cfg.walk_length,
        rng_desc,
        desc_cfg.no_backtrack,
        desc_cfg.exclude_dup,
        desc_cfg.max_attempts_mult,
    )
    db_idx = DbIndex.build(db_desc, encode_base=desc_cfg.encode_base)
    db_cls = g_db.class_ids

    def _run_one(j: int) -> dict[str, float]:
        win_ids = list(range(j - window + 1, j + 1))
        # Preload only the 30 frames of this window into RAM before timers start
        raw_win: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for fid in win_ids:
            cid_w, _ = seq_b.labels(fid)
            dep_w = seq_b.depth_m(fid)
            raw_win[fid] = (cid_w, dep_w)

        T_loc_w = invert(poses_b[win_ids[0]] @ P4)

        # (a) single end-frame blob extraction
        cid_j, dep_j = raw_win[j]
        t0 = time.perf_counter()
        extract_blobs(cid_j, dep_j, K_b, conv, blob_cfg)
        t_blob_1f = (time.perf_counter() - t0) * 1000.0

        # (b1) G_q with blobs recomputed for all 30 frames
        if args.skip_recomputed:
            t_gq_recomp = float("nan")
        else:
            t0 = time.perf_counter()
            g_q_re = SemanticGraph(graph_cfg)
            for fid in win_ids:
                cid_k, dep_k = raw_win[fid]
                bl_k = extract_blobs(cid_k, dep_k, K_b, conv, blob_cfg)
                g_q_re.add_frame(bl_k, T_loc_w @ (poses_b[fid] @ P4), fid)
            t_gq_recomp = (time.perf_counter() - t0) * 1000.0

        # (b2) G_q with blobs cached per frame
        t0 = time.perf_counter()
        g_q = SemanticGraph(graph_cfg)
        for fid in win_ids:
            g_q.add_frame(cached_blobs[fid], T_loc_w @ (poses_b[fid] @ P4), fid)
        t_gq_cached = (time.perf_counter() - t0) * 1000.0

        # (c) random-walk descriptors for G_q
        t0 = time.perf_counter()
        q_desc = random_walk_descriptors(
            g_q,
            desc_cfg.n_walks,
            desc_cfg.walk_length,
            rng_desc,
            desc_cfg.no_backtrack,
            desc_cfg.exclude_dup,
            desc_cfg.max_attempts_mult,
        )
        t_desc = (time.perf_counter() - t0) * 1000.0

        # (d) matching against DbIndex
        t0 = time.perf_counter()
        q_idx, db_i, _ = match(q_desc, db_idx, db_cls, k=match_cfg.top_k)
        t_match = (time.perf_counter() - t0) * 1000.0

        # (e) Stage A back-end (RANSAC + GN)
        T_local_cam_j = g_q.frame_pose(j)
        rng_state_pre_back = rng_back.bit_generator.state
        t0 = time.perf_counter()
        est_a = localize_query_stage_a(g_q, g_db, (q_idx, db_i), T_local_cam_j, backend_cfg, rng_back)
        t_back = (time.perf_counter() - t0) * 1000.0

        # (f) Optional Stage B pose-graph back-end (measured once cleanly per query)
        extra: dict[str, float] = {}
        if args.include_stage_b:
            rng_b_copy = np.random.default_rng()
            rng_b_copy.bit_generator.state = rng_state_pre_back
            t0 = time.perf_counter()
            T_r, inl_r, s_r = ransac_rigid(g_q.pos, g_db.pos, (q_idx, db_i), backend_cfg, rng_b_copy)
            t_r_end = time.perf_counter()
            if int(inl_r.sum()) >= 3 and np.isfinite(s_r):
                pose_graph_optimize(g_q, g_db, (q_idx, db_i), inl_r, T_r, backend_cfg)
            t_pg_end = time.perf_counter()
            t_stage_b_total = (t_pg_end - t0) * 1000.0
            t_pg_only = (t_pg_end - t_r_end) * 1000.0
            extra["backend_stage_b_ms"] = t_stage_b_total
            extra["pose_graph_only_ms"] = t_pg_only
            extra["total_cached_stage_b_ms"] = t_blob_1f + t_gq_cached + t_desc + t_match + t_stage_b_total

        if args.subtimers:
            t0 = time.perf_counter()
            bl_comb = extract_blobs(cid_j, dep_j, K_b, conv, blob_cfg)
            g_q_comb = SemanticGraph(graph_cfg)
            for fid in win_ids:
                g_q_comb.add_frame(cached_blobs[fid], T_loc_w @ (poses_b[fid] @ P4), fid)
            t_comb_ms = (time.perf_counter() - t0) * 1000.0

            bl_sub, bsub = _extract_blobs_subtimed(cid_j, dep_j, K_b, conv, blob_cfg)
            assert len(bl_sub) == len(bl_comb)

            tg0 = time.perf_counter()
            tg_q = _TimedSemanticGraph(graph_cfg)
            for fid in win_ids:
                tg_q.add_frame(cached_blobs[fid], T_loc_w @ (poses_b[fid] @ P4), fid)
            t_tg_total_ms = (time.perf_counter() - tg0) * 1000.0
            assert tg_q.num_vertices == g_q.num_vertices and tg_q.num_edges == g_q.num_edges

            extra.update(bsub)
            extra["combined_blob_plus_gq_cached_ms"] = t_comb_ms
            extra["gq_sub_merging_ms"] = tg_q.t_merging_ms
            extra["gq_sub_edges_ms"] = tg_q.t_edges_ms
            extra["gq_sub_other_ms"] = max(0.0, t_tg_total_ms - tg_q.t_merging_ms - tg_q.t_edges_ms)
            extra["gq_sub_wrapped_total_ms"] = t_tg_total_ms

        del raw_win
        gc.collect()

        rec: dict[str, float] = {
            "j": int(j),
            "blob_single_frame_ms": t_blob_1f,
            "gq_recomputed_30f_ms": t_gq_recomp,
            "gq_cached_30f_ms": t_gq_cached,
            "desc_gen_ms": t_desc,
            "match_ms": t_match,
            "backend_stage_a_ms": t_back,
            "total_cached_incremental_ms": t_blob_1f + t_gq_cached + t_desc + t_match + t_back,
            "total_recomputed_window_ms": t_gq_recomp + t_desc + t_match + t_back,
        }
        rec.update(extra)
        return rec

    # 3 warm-up queries
    for jw in warmup_j:
        _run_one(jw)

    # 30 timed benchmark queries
    per_query = [_run_one(jb) for jb in bench_j]

    keys = [
        "blob_single_frame_ms",
        "gq_recomputed_30f_ms",
        "gq_cached_30f_ms",
        "desc_gen_ms",
        "match_ms",
        "backend_stage_a_ms",
        "total_cached_incremental_ms",
        "total_recomputed_window_ms",
    ]
    if args.include_stage_b:
        keys.extend(["backend_stage_b_ms", "pose_graph_only_ms", "total_cached_stage_b_ms"])
    if args.subtimers:
        keys.extend([
            "combined_blob_plus_gq_cached_ms",
            "blob_sub_backproject_ms",
            "blob_sub_morphology_ms",
            "blob_sub_connected_components_ms",
            "blob_sub_medians_ms",
            "blob_sub_sum_ms",
            "gq_sub_merging_ms",
            "gq_sub_edges_ms",
            "gq_sub_other_ms",
            "gq_sub_wrapped_total_ms",
        ])
    summary = {k: _stats([r[k] for r in per_query]) for k in keys}

    payload: dict[str, Any] = {
        "cpu_model": _get_cpu_model(),
        "env": thread_env,
        "pin_cpu": args.pin_cpu,
        "skip_recomputed": bool(args.skip_recomputed),
        "subtimers": bool(args.subtimers),
        "config_path": os.path.relpath(Path(args.config).resolve(), _REPO).replace("\\", "/"),
        "kept_ids": [int(c) for c in cfg["classes"]["kept_ids"]],
        "n_warmup": len(warmup_j),
        "n_bench": len(bench_j),
        "warmup_windows_j": warmup_j,
        "bench_windows_j": bench_j,
        "db_vertices": int(g_db.num_vertices),
        "db_edges": int(g_db.num_edges),
        "variants_note": {
            "gq_recomputed_30f_ms": "G_q built over 30 frames with extract_blobs recomputed for all 30 frames",
            "gq_cached_30f_ms": "G_q built over 30 frames using pre-cached per-frame blobs (SemanticGraph.add_frame only)",
            "total_cached_incremental_ms": "blob_single_frame_ms + gq_cached_30f_ms + desc_gen_ms + match_ms + backend_stage_a_ms",
            "total_recomputed_window_ms": "gq_recomputed_30f_ms + desc_gen_ms + match_ms + backend_stage_a_ms",
        },
        "summary_ms": summary,
        "per_query": per_query,
    }

    out_json = out_dir / f"{args.out_prefix}.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Readable Markdown table
    labels = {
        "blob_single_frame_ms": "(a) Blob extraction (1 frame)",
        "gq_recomputed_30f_ms": "(b1) G_q 30-frame [blobs RECOMPUTED]",
        "gq_cached_30f_ms": "(b2) G_q 30-frame [blobs CACHED]",
        "desc_gen_ms": "(c) Random-walk descriptors (G_q)",
        "match_ms": "(d) Descriptor matching (DbIndex)",
        "backend_stage_a_ms": "(e) Stage A back-end (RANSAC+GN)",
        "backend_stage_b_ms": "(f) Stage B back-end (RANSAC+pose_graph)",
        "pose_graph_only_ms": "(f2) Stage B pose_graph_optimize only",
        "total_cached_incremental_ms": "Total [Stage A, incremental 1f blob + (b2) cached G_q]",
        "total_cached_stage_b_ms": "Total [Stage B, incremental 1f blob + (b2) cached G_q]",
        "total_recomputed_window_ms": "Total [Stage A, full 30f recomputed (b1) G_q]",
        "combined_blob_plus_gq_cached_ms": "Combined [1f blob + (b2) cached G_q]",
        "blob_sub_backproject_ms": "  blob sub: backproject",
        "blob_sub_morphology_ms": "  blob sub: morphology (dilate+erode)",
        "blob_sub_connected_components_ms": "  blob sub: connectedComponentsWithStats",
        "blob_sub_medians_ms": "  blob sub: 3D medians loop",
        "blob_sub_sum_ms": "  blob sub: sum of 4 sub-stages",
        "gq_sub_merging_ms": "  G_q sub: vertex merging (_find_or_create_vertex)",
        "gq_sub_edges_ms": "  G_q sub: edge construction (_add_edges_for_frame)",
        "gq_sub_other_ms": "  G_q sub: transform + obs bookkeeping",
        "gq_sub_wrapped_total_ms": "  G_q sub: wrapped total",
    }
    md_lines = [
        f"# Single-Thread Timing (`{args.out_prefix}.json`)\n",
        f"- **CPU**: {payload['cpu_model']} (`pin_cpu={args.pin_cpu}`)\n",
        f"- **Threads**: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`\n",
        f"- **Windows**: {len(warmup_j)} warm-up + {len(bench_j)} timed (`bench_windows.json`); `G_db` V={g_db.num_vertices}, E={g_db.num_edges}\n\n",
        "| Stage & Variant | Mean (ms) | Std (ms) | Median (ms) | p95 (ms) |\n",
        "|---|---:|---:|---:|---:|\n",
    ]
    for k in keys:
        s = summary[k]
        md_lines.append(
            f"| {labels[k]} | {s['mean']:.2f} | {s['std']:.2f} | {s['median']:.2f} | {s['p95']:.2f} |\n"
        )
    out_md = out_dir / f"{args.out_prefix}.md"
    out_md.write_text("".join(md_lines), encoding="utf-8")

    print("".join(md_lines))
    print(f"Saved {out_json} and {out_md}")


if __name__ == "__main__":
    main()
