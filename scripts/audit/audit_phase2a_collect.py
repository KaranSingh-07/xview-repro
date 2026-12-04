#!/usr/bin/env python
"""Phase 2A controlled data collector (no changes to pipeline logic or default.yaml).

Modes:
  * ``--mode seed --seed S``:
      Runs exact Stage A evaluation for seed ``S`` (stride=1, 872 windows) using
      ``reports/.seq_cache.pkl`` and exact ``src/xview/`` functions, logging:
      - ``reports/audit/q3/per_query_seed_{S}.csv`` (Q1a/b/d, Q2a, Q3a/b/c/d)
      - ``reports/audit/q1/vertex_offsets_seed_{S}.npz`` (Q1c exact 3D vertex offsets)
  * ``--mode ablation --ablation {6a,6b,6c,6e}``:
      Re-runs the specified config-driven ablation at stride=2 using
      ``reports/.seq_cache.pkl`` and saves per-query rows to
      ``reports/audit/q2/ablation_{tag}_per_query.csv`` so both ``s <= t_c`` and
      ``n_inliers >= tau`` PR metrics & bootstrap CIs can be computed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.backend import (  # noqa: E402
    BackendConfig,
    ransac_rigid,
    refine_gauss_newton,
)
from xview.blobs import BlobConfig, load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.descriptors import DescriptorConfig, random_walk_descriptors  # noqa: E402
from xview.geometry import make_convention_matrix, transform_points  # noqa: E402
from xview.graph import GraphConfig  # noqa: E402
from xview.matching import DbIndex, MatchingConfig, match  # noqa: E402
from xview.metrics import loc_error  # noqa: E402
from xview.pipeline import (  # noqa: E402
    SequenceCache,
    _build_db_graph_from_cache,
    _build_query_graph_from_cache,
    build_sequence_cache,
    filter_blob_cache,
)


def _load_cache(seq_f: SynthiaSeq, seq_b: SynthiaSeq, conv, cfg: dict) -> SequenceCache:
    for cand in (_REPO / "reports" / ".seq_cache.pkl", _REPO / "cache" / ".seq_cache.pkl"):
        if cand.is_file():
            with open(cand, "rb") as fh:
                return pickle.load(fh)
    union_ids = set(int(c) for c in cfg["classes"]["kept_ids"])
    for grp_ids in cfg["ablations"]["class_groups"].values():
        union_ids.update(int(c) for c in grp_ids)
    ucfg = copy.deepcopy(cfg)
    ucfg["classes"]["kept_ids"] = sorted(union_ids)
    return build_sequence_cache(seq_f, seq_b, conv, BlobConfig.from_dict(ucfg), progress_every=150)


def run_seed_audit(seed: int, cfg: dict, conv, seq_f: SynthiaSeq, seq_b: SynthiaSeq, cache: SequenceCache) -> None:
    run_cfg = copy.deepcopy(cfg)
    run_cfg["descriptors"]["seed"] = seed
    run_cfg["pipeline"]["seed"] = seed

    blob_cfg = BlobConfig.from_dict(run_cfg)
    graph_cfg = GraphConfig.from_dict(run_cfg)
    desc_cfg = DescriptorConfig.from_dict(run_cfg)
    match_cfg = MatchingConfig.from_dict(run_cfg)
    backend_cfg = BackendConfig.from_dict(run_cfg)

    window = int(run_cfg["graph"]["query_window_frames"])
    stride = int(run_cfg["graph"]["query_window_stride"])
    rng_desc = np.random.default_rng(desc_cfg.seed)
    rng_backend = np.random.default_rng(int(run_cfg["pipeline"]["seed"]))

    blobs_f_filt = filter_blob_cache(cache.blobs_f, blob_cfg.kept_class_ids)
    blobs_b_filt = filter_blob_cache(cache.blobs_b, blob_cfg.kept_class_ids)
    g_db = _build_db_graph_from_cache(seq_f.frame_ids(), blobs_f_filt, cache.poses_f, conv, graph_cfg)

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
    db_cls = g_db.class_ids
    db_pos = g_db.pos

    # Pre-group DB positions by class ID for Q1c nearest same-class vertex offset
    db_by_cls: dict[int, np.ndarray] = {}
    for cid in np.unique(db_cls).tolist():
        db_by_cls[int(cid)] = db_pos[db_cls == cid]

    all_b_ids = seq_b.frame_ids()
    available_b = set(all_b_ids)
    end_frames = list(range(all_b_ids[0] + window - 1, all_b_ids[-1] + 1, stride))
    P4 = make_convention_matrix(conv.P)
    thresh_m = backend_cfg.inlier_thresh_m

    rows: list[dict[str, Any]] = []
    nn_same_cls_dists: list[np.ndarray] = []
    matched_pair_dists: list[np.ndarray] = []
    inlier_pair_dists: list[np.ndarray] = []

    for j in end_frames:
        g_q = _build_query_graph_from_cache(j, window, available_b, blobs_b_filt, cache.poses_b, conv, graph_cfg)
        T_local_cam_j = g_q.frame_pose(j)
        first = j - window + 1
        T_world_first = cache.poses_b[first] @ P4

        q_desc = random_walk_descriptors(
            g_q,
            n=desc_cfg.n_walks,
            m=desc_cfg.walk_length,
            rng=rng_desc,
            no_backtrack=desc_cfg.no_backtrack,
            exclude_dup=desc_cfg.exclude_dup,
            max_attempts_mult=desc_cfg.max_attempts_mult,
        )
        q_idx, db_idx, _ = match(q_desc, db_index, db_cls, k=match_cfg.top_k)

        q_pos = g_q.pos
        T_ransac, inlier_mask, s_ransac = ransac_rigid(q_pos, db_pos, (q_idx, db_idx), backend_cfg, rng_backend)
        n_inliers = int(inlier_mask.sum())
        if n_inliers < 3 or not np.isfinite(s_ransac):
            T_db_q = np.eye(4, dtype=np.float64)
            s_final = float("inf")
            rms_all = float("inf")
            mean_inl_dist = float("inf")
        else:
            T_db_q, s_final = refine_gauss_newton(q_pos, db_pos, (q_idx, db_idx), inlier_mask, T_ransac, backend_cfg)
            P_q_all = q_pos[q_idx]
            P_db_all = db_pos[db_idx]
            res_all = np.linalg.norm(transform_points(T_db_q, P_q_all) - P_db_all, axis=1)
            rms_all = float(np.sqrt(np.mean(res_all ** 2))) if len(res_all) else float("inf")
            mean_inl_dist = float(np.mean(res_all[inlier_mask]))

        T_db_cam_j = T_db_q @ T_local_cam_j
        T_gt_db_cam_j = cache.poses_b[j] @ P4
        err_m = loc_error(T_db_cam_j, T_gt_db_cam_j)

        # Ground-truth geometric evaluation ONLY (never enters solver)
        q_world_gt = transform_points(T_world_first, q_pos) if g_q.num_vertices > 0 else np.empty((0, 3))
        if len(q_idx) > 0:
            gt_pair_d = np.linalg.norm(q_world_gt[q_idx] - db_pos[db_idx], axis=1)
            matched_pair_dists.append(gt_pair_d.astype(np.float32))
            if n_inliers >= 3 and np.isfinite(s_ransac):
                inlier_pair_dists.append(gt_pair_d[inlier_mask].astype(np.float32))
            n_gt_5 = int(np.sum(gt_pair_d <= thresh_m))
            n_gt_10 = int(np.sum(gt_pair_d <= 10.0))
            n_gt_20 = int(np.sum(gt_pair_d <= 20.0))
            gt_med = float(np.median(gt_pair_d))
            gt_p90 = float(np.percentile(gt_pair_d, 90))
        else:
            n_gt_5 = n_gt_10 = n_gt_20 = 0
            gt_med = gt_p90 = float("nan")

        # Nearest same-class G_db vertex per G_q vertex under GT
        if g_q.num_vertices > 0:
            q_cls = g_q.class_ids
            q_nn = []
            for qi in range(g_q.num_vertices):
                cand = db_by_cls.get(int(q_cls[qi]))
                if cand is not None and len(cand) > 0:
                    q_nn.append(float(np.min(np.linalg.norm(cand - q_world_gt[qi][None, :], axis=1))))
            if q_nn:
                nn_same_cls_dists.append(np.asarray(q_nn, dtype=np.float32))

        M = len(q_idx)
        rows.append(
            {
                "seed": seed,
                "j": int(j),
                "n_q_vertices": int(g_q.num_vertices),
                "n_q_edges": int(g_q.num_edges),
                "n_matches": int(M),
                "n_inliers": n_inliers,
                "s": float(s_final),
                "rms_inliers_ransac": float(s_ransac),
                "rms_all_matches": float(rms_all),
                "mean_inlier_dist": float(mean_inl_dist),
                "inlier_ratio": (n_inliers / float(M)) if M > 0 else 0.0,
                "error_m": float(err_m),
                "n_gt_consistent_5m": n_gt_5,
                "n_gt_consistent_10m": n_gt_10,
                "n_gt_consistent_20m": n_gt_20,
                "frac_gt_consistent_5m": (n_gt_5 / float(M)) if M > 0 else 0.0,
                "frac_gt_consistent_20m": (n_gt_20 / float(M)) if M > 0 else 0.0,
                "gt_match_offset_median_m": gt_med,
                "gt_match_offset_p90_m": gt_p90,
            }
        )

    out_csv = _REPO / "results" / "per_query" / f"per_query_seed_{seed}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    out_npz = _REPO / "cache" / "q1" / f"vertex_offsets_seed_{seed}.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        nn_same_cls_dists=np.concatenate(nn_same_cls_dists) if nn_same_cls_dists else np.empty(0, dtype=np.float32),
        matched_pair_dists=np.concatenate(matched_pair_dists) if matched_pair_dists else np.empty(0, dtype=np.float32),
        inlier_pair_dists=np.concatenate(inlier_pair_dists) if inlier_pair_dists else np.empty(0, dtype=np.float32),
    )
    print(f"[seed={seed}] Saved {out_csv} ({len(rows)} rows) and {out_npz}")


def _run_one_setting(
    ab_tag: str,
    setting_label: str,
    run_cfg: dict,
    conv,
    seq_f: SynthiaSeq,
    seq_b: SynthiaSeq,
    cache: SequenceCache,
) -> list[dict[str, Any]]:
    blob_cfg = BlobConfig.from_dict(run_cfg)
    graph_cfg = GraphConfig.from_dict(run_cfg)
    desc_cfg = DescriptorConfig.from_dict(run_cfg)
    match_cfg = MatchingConfig.from_dict(run_cfg)
    backend_cfg = BackendConfig.from_dict(run_cfg)

    window = int(run_cfg["graph"]["query_window_frames"])
    stride = int(run_cfg["graph"]["query_window_stride"])
    rng_desc = np.random.default_rng(desc_cfg.seed)
    rng_backend = np.random.default_rng(int(run_cfg["pipeline"]["seed"]))

    blobs_f_filt = filter_blob_cache(cache.blobs_f, blob_cfg.kept_class_ids)
    blobs_b_filt = filter_blob_cache(cache.blobs_b, blob_cfg.kept_class_ids)
    g_db = _build_db_graph_from_cache(seq_f.frame_ids(), blobs_f_filt, cache.poses_f, conv, graph_cfg)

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
    db_cls = g_db.class_ids
    db_pos = g_db.pos

    all_b_ids = seq_b.frame_ids()
    available_b = set(all_b_ids)
    end_frames = list(range(all_b_ids[0] + window - 1, all_b_ids[-1] + 1, stride))
    P4 = make_convention_matrix(conv.P)

    rows: list[dict[str, Any]] = []
    for j in end_frames:
        g_q = _build_query_graph_from_cache(j, window, available_b, blobs_b_filt, cache.poses_b, conv, graph_cfg)
        T_local_cam_j = g_q.frame_pose(j)
        q_desc = random_walk_descriptors(
            g_q,
            n=desc_cfg.n_walks,
            m=desc_cfg.walk_length,
            rng=rng_desc,
            no_backtrack=desc_cfg.no_backtrack,
            exclude_dup=desc_cfg.exclude_dup,
            max_attempts_mult=desc_cfg.max_attempts_mult,
        )
        q_idx, db_idx, _ = match(q_desc, db_index, db_cls, k=match_cfg.top_k)
        T_ransac, inlier_mask, s_ransac = ransac_rigid(g_q.pos, db_pos, (q_idx, db_idx), backend_cfg, rng_backend)
        n_inliers = int(inlier_mask.sum())
        if n_inliers < 3 or not np.isfinite(s_ransac):
            T_db_q = np.eye(4, dtype=np.float64)
            s_final = float("inf")
        else:
            T_db_q, s_final = refine_gauss_newton(g_q.pos, db_pos, (q_idx, db_idx), inlier_mask, T_ransac, backend_cfg)
        err_m = loc_error(T_db_q @ T_local_cam_j, cache.poses_b[j] @ P4)
        rows.append(
            {
                "ablation": ab_tag,
                "setting": setting_label,
                "j": int(j),
                "db_vertices": int(g_db.num_vertices),
                "n_q_vertices": int(g_q.num_vertices),
                "n_matches": int(len(q_idx)),
                "n_inliers": n_inliers,
                "s": float(s_final),
                "error_m": float(err_m),
            }
        )
    print(f"[ablation={ab_tag} | {setting_label}] done ({len(rows)} queries, V_db={g_db.num_vertices})")
    return rows


def run_ablation_audit(ab_name: str, cfg: dict, conv, seq_f: SynthiaSeq, seq_b: SynthiaSeq, cache: SequenceCache) -> None:
    ab = cfg["ablations"]
    stride = int(ab["stride"])
    all_rows: list[dict[str, Any]] = []

    if ab_name == "6a":
        for n_w, m_len in ab["nm_pairs"]:
            c = copy.deepcopy(cfg)
            c["graph"]["query_window_stride"] = stride
            c["descriptors"]["n_walks"] = int(n_w)
            c["descriptors"]["walk_length"] = int(m_len)
            all_rows.extend(_run_one_setting("6a", f"n={n_w}, m={m_len}", c, conv, seq_f, seq_b, cache))
    elif ab_name == "6b":
        for qlen in ab["query_lengths"]:
            c = copy.deepcopy(cfg)
            c["graph"]["query_window_stride"] = stride
            c["graph"]["query_window_frames"] = int(qlen)
            all_rows.extend(_run_one_setting("6b", f"L={qlen} frames", c, conv, seq_f, seq_b, cache))
    elif ab_name == "6c":
        for md in ab["merge_dists_m"]:
            c = copy.deepcopy(cfg)
            c["graph"]["query_window_stride"] = stride
            c["graph"]["merge_dist_m"] = float(md)
            all_rows.extend(_run_one_setting("6c", f"merge={md:.0f}m", c, conv, seq_f, seq_b, cache))
    elif ab_name == "6e":
        for grp_name, grp_ids in ab["class_groups"].items():
            c = copy.deepcopy(cfg)
            c["graph"]["query_window_stride"] = stride
            c["classes"]["kept_ids"] = [int(x) for x in grp_ids]
            all_rows.extend(_run_one_setting("6e", grp_name, c, conv, seq_f, seq_b, cache))
    else:
        raise ValueError(f"Unknown ablation: {ab_name}")

    out_csv = _REPO / "results" / "per_query" / f"ablation_{ab_name}_per_query.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved {out_csv} ({len(all_rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2A accuracy audit data collector")
    parser.add_argument("--mode", choices=["seed", "ablation"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ablation", type=str, choices=["6a", "6b", "6c", "6e"], default="6a")
    args = parser.parse_args()

    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(_REPO / "configs" / "conventions.yaml")

    root = _REPO / cfg["dataset"]["root"]
    seq_f = SynthiaSeq(root, cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(root, cfg["pipeline"]["query_camera"])
    cache = _load_cache(seq_f, seq_b, conv, cfg)

    if args.mode == "seed":
        run_seed_audit(args.seed, cfg, conv, seq_f, seq_b, cache)
    else:
        run_ablation_audit(args.ablation, cfg, conv, seq_f, seq_b, cache)


if __name__ == "__main__":
    main()
