#!/usr/bin/env python
"""
run_phase5.py – Execute Phase 5 X-View experiments, ablations, timing, and sanity review.

Modes (run all by default, or select individually):
  * ``--stage full``    : 5-seed full run (seeds 0..4, stride 1)
  * ``--stage timing``  : Table I timing benchmark under OMP_NUM_THREADS=1 + CPU model
  * ``--stage ablations``: Config-driven ablations for Fig. 6a, 6b, 6c, 6e
  * ``--stage sanity``  : 3 random queries run step-by-step printing all array shapes
  * ``--stage stage_b_compare``: Stage B (pose-graph) comparison on seed 0 at stride 2

Usage
-----
    python -u scripts/run_phase5.py [--stage all|full|timing|ablations|sanity|stage_b_compare]
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import pickle
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO / "src"))

from xview.backend import (  # noqa: E402
    BackendConfig,
    localize_query_stage_b,
    ransac_rigid,
    refine_gauss_newton,
)
from xview.blobs import BlobConfig, ConventionConfig, extract_blobs, load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.descriptors import DescriptorConfig, encode_rows, random_walk_descriptors  # noqa: E402
from xview.geometry import backproject, make_convention_matrix  # noqa: E402
from xview.graph import GraphConfig, build_db_graph, build_query_graph  # noqa: E402
from xview.matching import DbIndex, MatchingConfig, match  # noqa: E402
from xview.metrics import (  # noqa: E402
    export_results_csv,
    loc_error,
    pr_curve,
    pr_curve_inliers,
    precision_at_recall,
    success_curve,
)
from xview.pipeline import SequenceCache, build_sequence_cache, run_evaluation  # noqa: E402


def get_cpu_model() -> str:
    """Return a human-readable CPU model string for Table I logging."""
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                text=True,
                timeout=10,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine() or "unknown"


def load_or_build_cache(
    seq_f: SynthiaSeq,
    seq_b: SynthiaSeq,
    conv: ConventionConfig,
    cfg: dict,
    cache_path: Path,
) -> SequenceCache:
    """Load pre-extracted blob/pose cache from disk or build it once."""
    if cache_path.is_file():
        print(f"Loading SequenceCache from {cache_path} …")
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    # Extract union of main kept classes and Fig. 6e classes so every ablation shares the cache
    union_ids = set(int(c) for c in cfg["classes"]["kept_ids"])
    for grp_ids in cfg["ablations"]["class_groups"].values():
        union_ids.update(int(c) for c in grp_ids)

    union_cfg = copy.deepcopy(cfg)
    union_cfg["classes"]["kept_ids"] = sorted(union_ids)
    blob_cfg = BlobConfig.from_dict(union_cfg)

    print(f"Building SequenceCache once for union class IDs {blob_cfg.kept_class_ids} …")
    cache = build_sequence_cache(seq_f, seq_b, conv, blob_cfg, progress_every=150)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved SequenceCache to {cache_path}")
    return cache


def run_full_5_seeds(
    seq_f: SynthiaSeq,
    seq_b: SynthiaSeq,
    cfg: dict,
    conv: ConventionConfig,
    cache: SequenceCache,
    report_dir: Path,
) -> dict[str, Any]:
    """Run Task 1: full stride-1 evaluation across seeds 0..4 and aggregate stats."""
    seeds = [int(s) for s in cfg["evaluation"]["full_run_seeds"]]
    t_L = float(cfg["evaluation"]["loc_thresh_m"])
    t_c_grid = [float(t) for t in cfg["evaluation"]["t_c_grid"]]
    d_grid = [float(d) for d in cfg["evaluation"]["success_grid_m"]]
    recall_levels = [float(r) for r in cfg["evaluation"]["recall_levels"]]

    per_seed_summaries: list[dict] = []
    prec_mat = []
    rec_mat = []
    succ_mat = []
    succ20_list = []
    p_at_r_mat = []

    print(f"\n=== Task 1: Full run (stride={cfg['graph']['query_window_stride']}) for seeds {seeds} ===")
    for seed in seeds:
        run_cfg = copy.deepcopy(cfg)
        run_cfg["descriptors"]["seed"] = seed
        run_cfg["pipeline"]["seed"] = seed
        run_cfg["evaluation"]["distance_thresholds_m"] = d_grid

        results, summary = run_evaluation(
            seq_f, seq_b, run_cfg, conv, seq_cache=cache, measure_blob_time=False,
        )
        csv_path = report_dir / f"full_seed_{seed}.csv"
        export_results_csv(results, csv_path)

        prec_mat.append(summary["precision"])
        rec_mat.append(summary["recall"])
        succ_vals = [summary["success_at_d"][d] for d in d_grid]
        succ_mat.append(succ_vals)
        succ20_list.append(summary["success_at_d"][20.0 if 20.0 in summary["success_at_d"] else t_L])
        p_at_r_mat.append([summary["precision_at_recall"][r] for r in recall_levels])
        per_seed_summaries.append({"seed": seed, **summary})

        p_str = ", ".join(
            f"R={r:.1f}:{100*summary['precision_at_recall'][r]:.1f}%"
            if np.isfinite(summary["precision_at_recall"][r]) else f"R={r:.1f}:n/a"
            for r in recall_levels
        )
        print(
            f"  seed={seed}: N={summary['n_queries']}, V_db={summary['db_vertices']}, "
            f"acc={100*summary['accepted_fraction']:.1f}%, "
            f"Succ@20m={100*succ20_list[-1]:.2f}%, {p_str}"
        )

    prec_arr = np.asarray(prec_mat, dtype=np.float64)
    rec_arr = np.asarray(rec_mat, dtype=np.float64)
    succ_arr = np.asarray(succ_mat, dtype=np.float64)
    p_at_r_arr = np.asarray(p_at_r_mat, dtype=np.float64)
    succ20_arr = np.asarray(succ20_list, dtype=np.float64)

    agg = {
        "seeds": seeds,
        "stride": int(cfg["graph"]["query_window_stride"]),
        "n_queries_per_seed": per_seed_summaries[0]["n_queries"],
        "db_vertices": per_seed_summaries[0]["db_vertices"],
        "db_edges": per_seed_summaries[0]["db_edges"],
        "t_L_m": t_L,
        "t_c_grid_m": t_c_grid,
        "precision_mean": np.mean(prec_arr, axis=0).tolist(),
        "precision_std": np.std(prec_arr, axis=0).tolist(),
        "recall_mean": np.mean(rec_arr, axis=0).tolist(),
        "recall_std": np.std(rec_arr, axis=0).tolist(),
        "success_grid_m": d_grid,
        "success_mean": np.mean(succ_arr, axis=0).tolist(),
        "success_std": np.std(succ_arr, axis=0).tolist(),
        "success_20m_mean": float(np.mean(succ20_arr)),
        "success_20m_std": float(np.std(succ20_arr)),
        "recall_levels": recall_levels,
        "precision_at_recall_mean": {
            r: (float(np.nanmean(p_at_r_arr[:, i])) if np.any(np.isfinite(p_at_r_arr[:, i])) else None)
            for i, r in enumerate(recall_levels)
        },
        "precision_at_recall_std": {
            r: (float(np.nanstd(p_at_r_arr[:, i])) if np.any(np.isfinite(p_at_r_arr[:, i])) else None)
            for i, r in enumerate(recall_levels)
        },
        "precision_at_recall_valid_seeds": {
            r: int(np.sum(np.isfinite(p_at_r_arr[:, i])))
            for i, r in enumerate(recall_levels)
        },
        "config": cfg,
    }
    out_yaml = report_dir / "full_summary_seeds0_4.yaml"
    with open(out_yaml, "w") as fh:
        yaml.dump(agg, fh, sort_keys=False)
    print(f"Saved 5-seed summary to {out_yaml}")
    print(
        f"  5-seed Succ@20m = {100*agg['success_20m_mean']:.2f}% ± {100*agg['success_20m_std']:.2f}%"
    )
    return agg


def run_timing_single_thread(
    root: Path,
    cfg: dict,
    conv_path: Path,
    report_dir: Path,
) -> dict[str, Any]:
    """Run Table I timing benchmark in a clean subprocess with OMP_NUM_THREADS=1."""
    print("\n=== Task 1: Table I timing benchmark (OMP_NUM_THREADS=1) ===")
    n_timing = int(cfg["evaluation"]["timing_num_queries"])
    cpu_model = get_cpu_model()

    script_code = f"""
import os, sys, time, yaml, numpy as np
sys.path.insert(0, r'{_REPO / "src"}')
from xview.blobs import BlobConfig, load_convention, extract_blobs
from xview.dataset import SynthiaSeq
from xview.descriptors import DescriptorConfig, random_walk_descriptors
from xview.graph import GraphConfig, build_db_graph, build_query_graph
from xview.matching import DbIndex, MatchingConfig, match
from xview.backend import BackendConfig, localize_query_stage_a
from xview.geometry import make_convention_matrix, invert

with open(r'{_REPO / "configs" / "default.yaml"}', 'r') as fh:
    cfg = yaml.safe_load(fh)
conv = load_convention(r'{conv_path}')
blob_cfg = BlobConfig.from_dict(cfg)
graph_cfg = GraphConfig.from_dict(cfg)
desc_cfg = DescriptorConfig.from_dict(cfg)
match_cfg = MatchingConfig.from_dict(cfg)
backend_cfg = BackendConfig.from_dict(cfg)

seq_f = SynthiaSeq(r'{root}', cfg['pipeline']['db_camera'])
seq_b = SynthiaSeq(r'{root}', cfg['pipeline']['query_camera'])
rng_d = np.random.default_rng(desc_cfg.seed)
rng_b = np.random.default_rng(cfg['pipeline']['seed'])

g_db = build_db_graph(seq_f, conv, blob_cfg, graph_cfg)
db_desc = random_walk_descriptors(g_db, desc_cfg.n_walks, desc_cfg.walk_length, rng_d,
                                  desc_cfg.no_backtrack, desc_cfg.exclude_dup, desc_cfg.max_attempts_mult)
db_idx = DbIndex.build(db_desc, encode_base=desc_cfg.encode_base)
db_cls = g_db.class_ids

window = int(cfg['graph']['query_window_frames'])
end_frames = np.linspace(window - 1, seq_b.frame_ids()[-1], {n_timing}, dtype=int).tolist()

# Preload raw frames into memory so disk PNG/txt I/O isn't conflated with algorithm compute,
# then time extract_blobs, G_q construction, random walks, matching, and back-end genuinely.
K_b = seq_b.K
P4 = make_convention_matrix(conv.P)
t_blob, t_graph, t_desc, t_match, t_back = [], [], [], [], []
raw_frames = {{}}
for j in end_frames:
    for fid in range(j - window + 1, j + 1):
        if fid not in raw_frames:
            cid, _ = seq_b.labels(fid)
            dep = seq_b.depth_m(fid)
            raw_frames[fid] = (cid, dep, seq_b.pose(fid))

blobs_cache = {{}}
for fid, (cid, dep, _) in raw_frames.items():
    t0 = time.perf_counter()
    blobs_cache[fid] = extract_blobs(cid, dep, K_b, conv, blob_cfg)
    t_blob.append((time.perf_counter() - t0) * 1000.0)

from xview.graph import SemanticGraph
for j in end_frames:
    tg0 = time.perf_counter()
    win_ids = list(range(j - window + 1, j + 1))
    T_loc_w = invert(raw_frames[win_ids[0]][2] @ P4)
    g_q = SemanticGraph(graph_cfg)
    for fid in win_ids:
        g_q.add_frame(blobs_cache[fid], T_loc_w @ (raw_frames[fid][2] @ P4), fid)
    t_graph.append((time.perf_counter() - tg0) * 1000.0)

    td0 = time.perf_counter()
    q_desc = random_walk_descriptors(g_q, desc_cfg.n_walks, desc_cfg.walk_length, rng_d,
                                     desc_cfg.no_backtrack, desc_cfg.exclude_dup, desc_cfg.max_attempts_mult)
    t_desc.append((time.perf_counter() - td0) * 1000.0)

    tm0 = time.perf_counter()
    qi, di, _ = match(q_desc, db_idx, db_cls, k=match_cfg.top_k)
    t_match.append((time.perf_counter() - tm0) * 1000.0)

    tb0 = time.perf_counter()
    localize_query_stage_a(g_q, g_db, (qi, di), g_q.frame_pose(j), backend_cfg, rng_b)
    t_back.append((time.perf_counter() - tb0) * 1000.0)

res = {{
    'blob_ms_mean': float(np.mean(t_blob)), 'blob_ms_std': float(np.std(t_blob)),
    'graph_ms_mean': float(np.mean(t_graph)), 'graph_ms_std': float(np.std(t_graph)),
    'desc_ms_mean': float(np.mean(t_desc)), 'desc_ms_std': float(np.std(t_desc)),
    'match_ms_mean': float(np.mean(t_match)), 'match_ms_std': float(np.std(t_match)),
    'backend_ms_mean': float(np.mean(t_back)), 'backend_ms_std': float(np.std(t_back)),
}}
res['total_ms_mean'] = res['blob_ms_mean'] + res['graph_ms_mean'] + res['desc_ms_mean'] + res['match_ms_mean'] + res['backend_ms_mean']
print('TIMING_YAML_START')
print(yaml.safe_dump(res, sort_keys=False))
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    out = subprocess.check_output(
        [sys.executable, "-c", script_code],
        env=env,
        text=True,
    )
    yaml_text = out.split("TIMING_YAML_START", 1)[1].strip()
    timing = yaml.safe_load(yaml_text)
    timing["cpu_model"] = cpu_model
    timing["omp_num_threads"] = 1
    timing["n_queries"] = n_timing

    out_path = report_dir / "table1_timing.yaml"
    with open(out_path, "w") as fh:
        yaml.dump(timing, fh, sort_keys=False)
    print(f"CPU: {cpu_model}")
    for k, v in timing.items():
        if k.endswith("_mean"):
            print(f"  {k:<18}: {v:7.2f} ms")
    print(f"Saved {out_path}")
    return timing


def _write_ablation_csv(rows: list[dict], out_path: Path) -> None:
    """Write ablation sweep rows (one row per setting × t_c threshold) to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "setting", "n_queries", "db_vertices", "accepted_fraction",
        "success_20m", "p_at_r02", "p_at_r03", "p_at_r04",
        "mean_t_total_ms", "t_c_m", "precision", "recall",
    ]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _ablation_rows_for_summary(label: str, summary: dict) -> list[dict]:
    """Expand one evaluation summary dict into PR-curve CSV rows."""
    p_at_r = summary["precision_at_recall"]
    rows = []
    for t_c, p, r in zip(summary["t_c_grid_m"], summary["precision"], summary["recall"]):
        rows.append({
            "setting": label,
            "n_queries": summary["n_queries"],
            "db_vertices": summary["db_vertices"],
            "accepted_fraction": summary["accepted_fraction"],
            "success_20m": summary["success_at_d"][20.0],
            "p_at_r02": p_at_r.get(0.2, np.nan),
            "p_at_r03": p_at_r.get(0.3, np.nan),
            "p_at_r04": p_at_r.get(0.4, np.nan),
            "mean_t_total_ms": summary["mean_t_total_ms"],
            "t_c_m": t_c,
            "precision": p,
            "recall": r,
        })
    return rows


def run_ablations(
    seq_f: SynthiaSeq,
    seq_b: SynthiaSeq,
    cfg: dict,
    conv: ConventionConfig,
    cache: SequenceCache,
    report_dir: Path,
) -> None:
    """Run Task 2: config-only ablations (Fig. 6a, 6b, 6c, 6e)."""
    ab = cfg["ablations"]
    base_stride = int(ab["stride"])

    # --- Fig. 6a: Descriptor (n, m) ---
    print("\n=== Ablation 6a: Descriptor (n, m) ===")
    rows_6a: list[dict] = []
    for n_w, m_len in ab["nm_pairs"]:
        c = copy.deepcopy(cfg)
        c["graph"]["query_window_stride"] = base_stride
        c["descriptors"]["n_walks"] = int(n_w)
        c["descriptors"]["walk_length"] = int(m_len)
        _, s = run_evaluation(seq_f, seq_b, c, conv, seq_cache=cache)
        lbl = f"n={n_w}, m={m_len}"
        rows_6a.extend(_ablation_rows_for_summary(lbl, s))
        print(f"  {lbl}: Succ@20m={100*s['success_at_d'][20.0]:.2f}%, total={s['mean_t_total_ms']:.1f}ms")
    _write_ablation_csv(rows_6a, report_dir / "ablation_6a_nm.csv")

    # --- Fig. 6b: Query length (15 vs 30) ---
    print("\n=== Ablation 6b: Query window length ===")
    rows_6b: list[dict] = []
    for qlen in ab["query_lengths"]:
        c = copy.deepcopy(cfg)
        c["graph"]["query_window_stride"] = base_stride
        c["graph"]["query_window_frames"] = int(qlen)
        _, s = run_evaluation(seq_f, seq_b, c, conv, seq_cache=cache)
        lbl = f"L={qlen} frames"
        rows_6b.extend(_ablation_rows_for_summary(lbl, s))
        print(f"  {lbl}: Succ@20m={100*s['success_at_d'][20.0]:.2f}%, N={s['n_queries']}")
    _write_ablation_csv(rows_6b, report_dir / "ablation_6b_query_len.csv")

    # --- Fig. 6c: Merge distance (5, 10, 20 m) ---
    print("\n=== Ablation 6c: Merge distance ===")
    rows_6c: list[dict] = []
    for md in ab["merge_dists_m"]:
        c = copy.deepcopy(cfg)
        c["graph"]["query_window_stride"] = base_stride
        c["graph"]["merge_dist_m"] = float(md)
        _, s = run_evaluation(seq_f, seq_b, c, conv, seq_cache=cache)
        lbl = f"merge={md:.0f}m"
        rows_6c.extend(_ablation_rows_for_summary(lbl, s))
        print(f"  {lbl}: Succ@20m={100*s['success_at_d'][20.0]:.2f}%, V_db={s['db_vertices']}")
    _write_ablation_csv(rows_6c, report_dir / "ablation_6c_merge_dist.csv")

    # --- Fig. 6e: Class groups (static / dynamic / all) ---
    print("\n=== Ablation 6e: Class groups ===")
    rows_6e: list[dict] = []
    for grp_name, grp_ids in ab["class_groups"].items():
        c = copy.deepcopy(cfg)
        c["graph"]["query_window_stride"] = base_stride
        c["classes"]["kept_ids"] = [int(x) for x in grp_ids]
        _, s = run_evaluation(seq_f, seq_b, c, conv, seq_cache=cache)
        rows_6e.extend(_ablation_rows_for_summary(grp_name, s))
        print(
            f"  {grp_name} ({grp_ids}): Succ@20m={100*s['success_at_d'][20.0]:.2f}%, "
            f"acc={100*s['accepted_fraction']:.1f}%, V_db={s['db_vertices']}"
        )
    _write_ablation_csv(rows_6e, report_dir / "ablation_6e_classes.csv")


def run_sanity_review(
    seq_f: SynthiaSeq,
    seq_b: SynthiaSeq,
    cfg: dict,
    conv: ConventionConfig,
    cache: SequenceCache,
    report_dir: Path,
) -> None:
    """Task 5: Re-run 3 random queries step-by-step and print every intermediate array shape."""
    blob_cfg = BlobConfig.from_dict(cfg)
    graph_cfg = GraphConfig.from_dict(cfg)
    desc_cfg = DescriptorConfig.from_dict(cfg)
    match_cfg = MatchingConfig.from_dict(cfg)
    backend_cfg = BackendConfig.from_dict(cfg)
    window = int(cfg["graph"]["query_window_frames"])

    rng_pick = np.random.default_rng(int(cfg["evaluation"]["sanity_seed"]))
    rng_desc = np.random.default_rng(desc_cfg.seed)
    rng_back = np.random.default_rng(int(cfg["pipeline"]["seed"]))

    # Build G_db from cache
    from xview.pipeline import _build_db_graph_from_cache, filter_blob_cache
    g_db = _build_db_graph_from_cache(
        seq_f.frame_ids(), filter_blob_cache(cache.blobs_f, blob_cfg.kept_class_ids),
        cache.poses_f, conv, graph_cfg,
    )
    db_desc = random_walk_descriptors(
        g_db, desc_cfg.n_walks, desc_cfg.walk_length, rng_desc,
        desc_cfg.no_backtrack, desc_cfg.exclude_dup, desc_cfg.max_attempts_mult,
    )
    db_codes = encode_rows(db_desc, base=desc_cfg.encode_base)
    db_index = DbIndex.build(db_desc, encode_base=desc_cfg.encode_base)

    all_b_ids = seq_b.frame_ids()
    min_j = all_b_ids[0] + window - 1
    max_j = all_b_ids[-1]
    n_sanity = int(cfg["evaluation"]["sanity_num_queries"])
    chosen_js = sorted(rng_pick.choice(np.arange(min_j, max_j + 1), size=n_sanity, replace=False).tolist())

    P4 = make_convention_matrix(conv.P)
    K_b = seq_b.K
    lines: list[str] = [
        f"Sanity Review ({n_sanity} random queries, seed={cfg['evaluation']['sanity_seed']})",
        f"G_db: class_ids {g_db.class_ids.shape} ({g_db.class_ids.dtype}), "
        f"pos {g_db.pos.shape} ({g_db.pos.dtype}), "
        f"db_desc {db_desc.shape} ({db_desc.dtype}), db_codes {db_codes.shape} ({db_codes.dtype})",
    ]

    for j in chosen_js:
        cid_j, inst_j = seq_b.labels(j)
        depth_j = seq_b.depth_m(j)
        pts_cam_j = backproject(depth_j, K_b, conv.depth_mode)
        blobs_j = extract_blobs(cid_j, depth_j, K_b, conv, blob_cfg)

        g_q = build_query_graph(seq_b, j, window, conv, blob_cfg, graph_cfg, precomputed_blobs=cache.blobs_b)
        q_desc = random_walk_descriptors(
            g_q, desc_cfg.n_walks, desc_cfg.walk_length, rng_desc,
            desc_cfg.no_backtrack, desc_cfg.exclude_dup, desc_cfg.max_attempts_mult,
        )
        q_codes = encode_rows(q_desc, base=desc_cfg.encode_base)
        q_idx, db_idx, scores = match(q_desc, db_index, g_db.class_ids, k=match_cfg.top_k)

        T_ransac, inlier_mask, s_ransac = ransac_rigid(g_q.pos, g_db.pos, (q_idx, db_idx), backend_cfg, rng_back)
        T_gn, s_gn = refine_gauss_newton(g_q.pos, g_db.pos, (q_idx, db_idx), inlier_mask, T_ransac, backend_cfg)
        T_local_cam_j = g_q.frame_pose(j)
        T_db_cam_j = T_gn @ T_local_cam_j
        T_gt_j = seq_b.pose(j) @ P4
        err_m = loc_error(T_db_cam_j, T_gt_j)

        lines.extend([
            f"\n--- Query j={j} (window {j - window + 1}..{j}) ---",
            f"  class_id_img    : shape={cid_j.shape}, dtype={cid_j.dtype}",
            f"  instance_img    : shape={inst_j.shape}, dtype={inst_j.dtype}",
            f"  depth_m         : shape={depth_j.shape}, dtype={depth_j.dtype}",
            f"  pts_cam         : shape={pts_cam_j.shape}, dtype={pts_cam_j.dtype}",
            f"  blobs(frame j)  : len={len(blobs_j)}, centre_cam shape={blobs_j[0].centre_cam.shape if blobs_j else None}",
            f"  G_q.class_ids   : shape={g_q.class_ids.shape}, dtype={g_q.class_ids.dtype}",
            f"  G_q.pos         : shape={g_q.pos.shape}, dtype={g_q.pos.dtype}",
            f"  G_q.first_frame : shape={g_q.first_frame.shape}, dtype={g_q.first_frame.dtype}",
            f"  G_q.observations: len={len(g_q.observations)}",
            f"  q_desc          : shape={q_desc.shape}, dtype={q_desc.dtype}",
            f"  q_codes         : shape={q_codes.shape}, dtype={q_codes.dtype}",
            f"  match q_idx     : shape={q_idx.shape}, dtype={q_idx.dtype}",
            f"  match db_idx    : shape={db_idx.shape}, dtype={db_idx.dtype}",
            f"  match scores    : shape={scores.shape}, dtype={scores.dtype}",
            f"  T_ransac        : shape={T_ransac.shape}, dtype={T_ransac.dtype}, det(R)={np.linalg.det(T_ransac[:3,:3]):.6f}, s={s_ransac:.4f}",
            f"  inlier_mask     : shape={inlier_mask.shape}, dtype={inlier_mask.dtype}, n_inliers={int(inlier_mask.sum())}",
            f"  T_gn (T_db_q)   : shape={T_gn.shape}, dtype={T_gn.dtype}, det(R)={np.linalg.det(T_gn[:3,:3]):.6f}, s={s_gn:.4f}",
            f"  T_local_cam(j)  : shape={T_local_cam_j.shape}, dtype={T_local_cam_j.dtype}",
            f"  T_db_cam_j      : shape={T_db_cam_j.shape}, dtype={T_db_cam_j.dtype}, loc_error={err_m:.2f} m",
        ])

    text = "\n".join(lines)
    out_txt = report_dir / "sanity_review.txt"
    out_txt.write_text(text, encoding="utf-8")
    print(f"\n{text}")
    print(f"Saved {out_txt}")


def _summarize_stage_metrics(
    err: np.ndarray,
    s_vals: np.ndarray,
    n_inl: np.ndarray,
    d_grid: list[float],
    t_L: float,
    recall_lvls: list[float],
) -> dict[str, Any]:
    """Compute Acc@20m, Success@d, and ``n_inliers`` / ``s`` PR stats (positive: error <= t_L)."""
    acc = np.isfinite(s_vals)
    pos = err <= t_L
    succ = success_curve(err, acc, d_grid)

    max_inl = int(np.max(n_inl[acc])) if np.any(acc) else 3
    tau_grid = np.arange(max_inl, 2, -1, dtype=np.int64)
    p_i, r_i, _ = pr_curve_inliers(err, n_inl, s_vals, tau_grid, t_L=t_L)
    pr_i_lvls = precision_at_recall(p_i, r_i, recall_lvls)
    auc_i = float(np.trapezoid(
        np.concatenate([[p_i[0]], p_i]) if len(r_i) and r_i[0] > 0.0 else p_i,
        np.concatenate([[0.0], r_i]) if len(r_i) and r_i[0] > 0.0 else r_i,
    )) if len(r_i) else 0.0

    # Dense s-based PR using same recall = TP / (TP + FN)
    p_total = int(pos.sum())
    s_thresh = np.unique(s_vals[acc])
    s_thresh.sort()
    p_s = np.empty(len(s_thresh), dtype=np.float64)
    r_s = np.empty(len(s_thresh), dtype=np.float64)
    for k, tc in enumerate(s_thresh):
        a = acc & (s_vals <= tc)
        n_a = int(a.sum())
        tp = int((a & pos).sum())
        p_s[k] = (tp / float(n_a)) if n_a > 0 else 1.0
        r_s[k] = (tp / float(p_total)) if p_total > 0 else 0.0
    pr_s_lvls = precision_at_recall(p_s, r_s, recall_lvls)
    auc_s = float(np.trapezoid(
        np.concatenate([[p_s[0]], p_s]) if len(r_s) and r_s[0] > 0.0 else p_s,
        np.concatenate([[0.0], r_s]) if len(r_s) and r_s[0] > 0.0 else r_s,
    )) if len(r_s) else 0.0

    return {
        "n_queries": int(len(err)),
        "accepted_fraction": float(np.mean(acc)),
        "acc20_all": float(np.mean(pos)),
        "acc20_accepted": float(np.mean(pos[acc])) if np.any(acc) else 0.0,
        "median_error_m": float(np.median(err)),
        "success_at_d": {float(d): float(v) for d, v in zip(d_grid, succ.tolist())},
        "inlier_pr_auc": auc_i,
        "inlier_precision_at_recall": {
            float(r): (float(v) if np.isfinite(v) else None)
            for r, v in zip(recall_lvls, pr_i_lvls.tolist())
        },
        "s_pr_auc": auc_s,
        "s_precision_at_recall": {
            float(r): (float(v) if np.isfinite(v) else None)
            for r, v in zip(recall_lvls, pr_s_lvls.tolist())
        },
    }


def run_stage_b_compare(
    seq_f: SynthiaSeq,
    seq_b: SynthiaSeq,
    cfg: dict,
    conv: ConventionConfig,
    cache: SequenceCache,
    report_dir: Path,
) -> dict[str, Any]:
    """Run Stage B (pose-graph) on seed 0 at stride 2 and compare against Stage A."""
    seed = int(cfg["evaluation"]["full_run_seeds"][0])
    stride = int(cfg["ablations"]["stride"])
    t_L = float(cfg["evaluation"]["loc_thresh_m"])
    d_grid = [float(d) for d in cfg["evaluation"]["success_grid_m"]]
    recall_lvls = sorted(set(float(r) for r in cfg["evaluation"]["recall_levels"] + [0.2, 0.3, 0.4, 0.5]))

    run_cfg = copy.deepcopy(cfg)
    run_cfg["descriptors"]["seed"] = seed
    run_cfg["pipeline"]["seed"] = seed
    run_cfg["graph"]["query_window_stride"] = stride
    run_cfg["backend"]["mode"] = "stage_b"
    run_cfg["evaluation"]["distance_thresholds_m"] = d_grid

    print(f"\n=== Stage B comparison (seed={seed}, stride={stride}, kept_ids={run_cfg['classes']['kept_ids']}) ===")
    results_b, summary_b = run_evaluation(
        seq_f,
        seq_b,
        run_cfg,
        conv,
        backend_fn=localize_query_stage_b,
        seq_cache=cache,
        measure_blob_time=False,
    )
    csv_b = report_dir / "stage_b_seed0_stride2.csv"
    export_results_csv(results_b, csv_b)

    err_b = np.array([r.error_m for r in results_b], dtype=np.float64)
    s_b = np.array([r.s for r in results_b], dtype=np.float64)
    inl_b = np.array([r.n_inliers for r in results_b], dtype=np.int64)
    j_b = [r.j for r in results_b]

    stage_b_stats = _summarize_stage_metrics(err_b, s_b, inl_b, d_grid, t_L, recall_lvls)
    stage_b_stats.update({
        "db_vertices": int(summary_b["db_vertices"]),
        "db_edges": int(summary_b["db_edges"]),
        "mean_t_graph_ms": float(summary_b["mean_t_graph_ms"]),
        "mean_t_desc_ms": float(summary_b["mean_t_desc_ms"]),
        "mean_t_match_ms": float(summary_b["mean_t_match_ms"]),
        "mean_t_backend_ms": float(summary_b["mean_t_backend_ms"]),
        "mean_t_total_ms": float(summary_b["mean_t_total_ms"]),
    })

    out_summary: dict[str, Any] = {
        "seed": seed,
        "stride": stride,
        "t_L_m": t_L,
        "kept_ids": [int(x) for x in run_cfg["classes"]["kept_ids"]],
        "stage_b": stage_b_stats,
    }

    # Align Stage A baseline from reports/full_seed_0.csv at exact matching stride-2 windows
    csv_a = report_dir / f"full_seed_{seed}.csv"
    if csv_a.is_file():
        with open(csv_a, "r", newline="") as fh:
            all_rows_a = list(csv.DictReader(fh))
        j_set = set(j_b)
        rows_a = [r for r in all_rows_a if int(r["j"]) in j_set]
        err_a = np.array([float(r["error_m"]) for r in rows_a], dtype=np.float64)
        s_a = np.array([float(r["s"]) for r in rows_a], dtype=np.float64)
        inl_a = np.array([int(r["n_inliers"]) for r in rows_a], dtype=np.int64)
        stage_a_stats = _summarize_stage_metrics(err_a, s_a, inl_a, d_grid, t_L, recall_lvls)
        stage_a_stats["mean_t_backend_ms"] = float(np.mean([float(r["t_backend_ms"]) for r in rows_a]))
        stage_a_stats["mean_t_total_ms"] = float(np.mean([float(r["t_total_ms"]) for r in rows_a]))
        stage_a_stats["note"] = "Baseline sliced from reports/full_seed_0.csv (pre-fix kept_ids=[2..8,15], GN t=mean(P_db))"
        out_summary["stage_a_seed0_stride2_baseline"] = stage_a_stats

    out_yaml = report_dir / "stage_b_summary.yaml"
    with open(out_yaml, "w") as fh:
        yaml.dump(out_summary, fh, sort_keys=False)

    print(
        f"  Stage B: N={stage_b_stats['n_queries']}, V_db={stage_b_stats['db_vertices']}, "
        f"Acc@20m={100*stage_b_stats['acc20_all']:.2f}%, median={stage_b_stats['median_error_m']:.2f}m, "
        f"inlier PR AUC={stage_b_stats['inlier_pr_auc']:.4f}, "
        f"backend={stage_b_stats['mean_t_backend_ms']:.1f}ms, total={stage_b_stats['mean_t_total_ms']:.1f}ms"
    )
    print(f"Saved {csv_b} and {out_yaml}")
    return out_summary


def main() -> None:
    """Orchestrate Phase 5 experiments."""
    parser = argparse.ArgumentParser(description="Run Phase 5 X-View experiments")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "full", "timing", "ablations", "sanity", "stage_b_compare"],
    )
    parser.add_argument(
        "--root",
        type=str,
        default=str(_REPO / "data" / "synthia" / "SYNTHIA-SEQS-04-SUMMER"),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_REPO / "configs" / "default.yaml"),
    )
    parser.add_argument(
        "--conventions",
        type=str,
        default=str(_REPO / "configs" / "conventions.yaml"),
    )
    args = parser.parse_args()

    with open(args.config, "r") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(args.conventions)

    root = Path(args.root)
    if not root.is_dir():
        sys.stderr.write(f"Dataset not found at {root}; see README, section Setup\n")
        sys.exit(1)
    report_dir = _REPO / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    seq_f = SynthiaSeq(root, cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(root, cfg["pipeline"]["query_camera"])

    if args.stage == "timing":
        run_timing_single_thread(root, cfg, Path(args.conventions), report_dir)
        return

    cache = load_or_build_cache(seq_f, seq_b, conv, cfg, report_dir / ".seq_cache.pkl")

    if args.stage in ("all", "full"):
        run_full_5_seeds(seq_f, seq_b, cfg, conv, cache, report_dir)
    if args.stage in ("all", "timing"):
        run_timing_single_thread(root, cfg, Path(args.conventions), report_dir)
    if args.stage in ("all", "ablations"):
        run_ablations(seq_f, seq_b, cfg, conv, cache, report_dir)
    if args.stage in ("all", "sanity"):
        run_sanity_review(seq_f, seq_b, cfg, conv, cache, report_dir)
    if args.stage == "stage_b_compare":
        run_stage_b_compare(seq_f, seq_b, cfg, conv, cache, report_dir)


if __name__ == "__main__":
    main()
