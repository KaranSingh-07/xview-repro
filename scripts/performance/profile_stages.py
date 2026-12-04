#!/usr/bin/env python
"""Task 1: Profile every X-View pipeline stage using cProfile over the 30 bench windows.

Saves ``.prof`` files, full pstats text dumps, and ``profile_summary.md``
(listing the top 5 hotspots per stage) into ``reports/audit/profile/``.
"""
from __future__ import annotations

import copy
import cProfile
import io
import json
import os
import pickle
import platform
import pstats
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.backend import BackendConfig, localize_query_stage_a  # noqa: E402
from xview.blobs import BlobConfig, extract_blobs, load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.descriptors import DescriptorConfig, random_walk_descriptors  # noqa: E402
from xview.geometry import invert, make_convention_matrix  # noqa: E402
from xview.graph import GraphConfig, SemanticGraph  # noqa: E402
from xview.matching import DbIndex, MatchingConfig, match  # noqa: E402
from xview.pipeline import _build_db_graph_from_cache, build_sequence_cache, filter_blob_cache  # noqa: E402


def _save_prof(pr: cProfile.Profile, prof_dir: Path, name: str, limit: int = 30) -> list[dict[str, Any]]:
    prof_path = prof_dir / f"{name}.prof"
    pr.dump_stats(str(prof_path))

    s_tot = io.StringIO()
    ps_tot = pstats.Stats(pr, stream=s_tot).sort_stats("tottime")
    ps_tot.print_stats(limit)

    s_cum = io.StringIO()
    ps_cum = pstats.Stats(pr, stream=s_cum).sort_stats("cumtime")
    ps_cum.print_stats(limit)

    txt_path = prof_dir / f"{name}.txt"
    txt_path.write_text(
        f"=== SORT BY TOTTIME ({name}) ===\n{s_tot.getvalue()}\n\n=== SORT BY CUMTIME ({name}) ===\n{s_cum.getvalue()}\n",
        encoding="utf-8",
    )

    # Extract top 5 by tottime (normalized function label)
    ps_raw = pstats.Stats(pr)
    entries = []
    for func, (cc, nc, tt, ct, _) in ps_raw.stats.items():
        fname, line, fn_name = func
        short_file = Path(fname).name if fname != "~" else "~"
        entries.append(
            {
                "func": f"{short_file}:{line}:{fn_name}",
                "ncalls": int(nc),
                "tottime_ms": tt * 1000.0,
                "cumtime_ms": ct * 1000.0,
            }
        )
    entries.sort(key=lambda x: x["tottime_ms"], reverse=True)
    return entries[:5]


def main() -> None:
    if platform.system() == "Windows":
        try:
            import ctypes
            ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(), 1)
        except Exception:
            pass

    prof_dir = _REPO / "cache" / "profile"
    prof_dir.mkdir(parents=True, exist_ok=True)

    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(_REPO / "configs" / "conventions.yaml")
    run_cfg = copy.deepcopy(cfg)
    run_cfg["descriptors"]["seed"] = 0
    run_cfg["pipeline"]["seed"] = 0

    blob_cfg = BlobConfig.from_dict(run_cfg)
    graph_cfg = GraphConfig.from_dict(run_cfg)
    desc_cfg = DescriptorConfig.from_dict(run_cfg)
    match_cfg = MatchingConfig.from_dict(run_cfg)
    backend_cfg = BackendConfig.from_dict(run_cfg)

    data_root = _REPO / run_cfg["dataset"]["root"]
    seq_f = SynthiaSeq(data_root, run_cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(data_root, run_cfg["pipeline"]["query_camera"])
    bench_obj = json.loads((_REPO / "results" / "reference" / "bench_windows.json").read_text(encoding="utf-8"))
    bench_j = [int(x) for x in bench_obj["bench_windows_j"]]
    window = int(run_cfg["graph"]["query_window_frames"])

    cache_file = next(
        (p for p in (_REPO / "reports" / ".seq_cache.pkl", _REPO / "cache" / ".seq_cache.pkl") if p.is_file()),
        None,
    )
    if cache_file is not None:
        with open(cache_file, "rb") as fh:
            sc = pickle.load(fh)
    else:
        sc = build_sequence_cache(seq_f, seq_b, conv, run_cfg)

    g_db = _build_db_graph_from_cache(
        seq_f.frame_ids(),
        filter_blob_cache(sc.blobs_f, blob_cfg.kept_class_ids),
        sc.poses_f,
        conv,
        graph_cfg,
    )
    rng_db = np.random.default_rng(desc_cfg.seed)
    db_desc = random_walk_descriptors(
        g_db, desc_cfg.n_walks, desc_cfg.walk_length, rng_db,
        desc_cfg.no_backtrack, desc_cfg.exclude_dup, desc_cfg.max_attempts_mult,
    )
    db_idx = DbIndex.build(db_desc, encode_base=desc_cfg.encode_base)
    db_cls = g_db.class_ids

    blobs_b = filter_blob_cache(sc.blobs_b, blob_cfg.kept_class_ids)
    poses_b = sc.poses_b
    P4 = make_convention_matrix(conv.P)
    K_b = seq_b.K

    # Preload raw frames for the 30 end frames before profiling blobs
    raw_frames = {j: (seq_b.labels(j)[0], seq_b.depth_m(j)) for j in bench_j}

    # 1. Profile Stage (a): extract_blobs (30 end frames)
    pr_a = cProfile.Profile()
    pr_a.enable()
    for j in bench_j:
        cid, dep = raw_frames[j]
        extract_blobs(cid, dep, K_b, conv, blob_cfg)
    pr_a.disable()
    top_a = _save_prof(pr_a, prof_dir, "stage_a_blobs")

    # 2. Profile Stage (b2): G_q 30-frame construction (cached blobs)
    g_qs = []
    pr_b2 = cProfile.Profile()
    pr_b2.enable()
    for j in bench_j:
        win_ids = range(j - window + 1, j + 1)
        T_loc_w = invert(poses_b[j - window + 1] @ P4)
        gq = SemanticGraph(graph_cfg)
        for fid in win_ids:
            gq.add_frame(blobs_b[fid], T_loc_w @ (poses_b[fid] @ P4), fid)
        g_qs.append((j, gq))
    pr_b2.disable()
    top_b2 = _save_prof(pr_b2, prof_dir, "stage_b2_gq")

    # 3. Profile Stage (c): random_walk_descriptors on G_q
    rng_desc = np.random.default_rng(0)
    q_descs = []
    pr_c = cProfile.Profile()
    pr_c.enable()
    for j, gq in g_qs:
        qd = random_walk_descriptors(
            gq, desc_cfg.n_walks, desc_cfg.walk_length, rng_desc,
            desc_cfg.no_backtrack, desc_cfg.exclude_dup, desc_cfg.max_attempts_mult,
        )
        q_descs.append((j, gq, qd))
    pr_c.disable()
    top_c = _save_prof(pr_c, prof_dir, "stage_c_descriptors")

    # 4. Profile Stage (d): descriptor matching
    matches_list = []
    pr_d = cProfile.Profile()
    pr_d.enable()
    for j, gq, qd in q_descs:
        qi, di, sc_arr = match(qd, db_idx, db_cls, k=match_cfg.top_k)
        matches_list.append((j, gq, qi, di))
    pr_d.disable()
    top_d = _save_prof(pr_d, prof_dir, "stage_d_matching")

    # 5. Profile Stage (e): Stage A back-end (RANSAC + GN)
    rng_back = np.random.default_rng(0)
    pr_e = cProfile.Profile()
    pr_e.enable()
    for j, gq, qi, di in matches_list:
        localize_query_stage_a(gq, g_db, (qi, di), gq.frame_pose(j), backend_cfg, rng_back)
    pr_e.disable()
    top_e = _save_prof(pr_e, prof_dir, "stage_e_backend")

    summary = {
        "stage_a_blobs": top_a,
        "stage_b2_gq": top_b2,
        "stage_c_descriptors": top_c,
        "stage_d_matching": top_d,
        "stage_e_backend": top_e,
    }
    (prof_dir / "profile_top5.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Task 1: Per-Stage `cProfile` Hotspots (30 Benchmark Windows, Single-Thread)",
        "",
        "Profiles captured over the 30 windows in `bench_windows.json` (`seed=0`, `OMP/MKL/OPENBLAS=1`, CPU 0 pinned).",
        "",
    ]
    titles = {
        "stage_e_backend": "Stage (e): Back-end (`ransac_rigid` + `refine_gauss_newton`) [Baseline ~131.5 ms/q]",
        "stage_a_blobs": "Stage (a): Blob Extraction (`extract_blobs`, 1 frame) [Baseline ~179.7 ms/q]",
        "stage_d_matching": "Stage (d): Descriptor Matching (`match`) [Baseline ~108.5 ms/q]",
        "stage_c_descriptors": "Stage (c): Random-Walk Descriptors (`random_walk_descriptors`) [Baseline ~56.2 ms/q]",
        "stage_b2_gq": "Stage (b2): Query Graph Construction (`SemanticGraph.add_frame`, unoptimized reference) [Baseline ~27.6 ms/q]",
    }
    for key in ["stage_e_backend", "stage_a_blobs", "stage_d_matching", "stage_c_descriptors", "stage_b2_gq"]:
        md.extend([f"## {titles[key]}", "", "| Rank | Function (`file:line:name`) | Calls (30w) | Total Self Time (ms) | Cum Time (ms) |", "|---:|---|---:|---:|---:|"])
        for i, e in enumerate(summary[key], 1):
            md.append(f"| {i} | `{e['func']}` | {e['ncalls']} | {e['tottime_ms']:.2f} | {e['cumtime_ms']:.2f} |")
        md.append("")
    (prof_dir / "profile_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Saved cProfile dumps & summary to {prof_dir}")


if __name__ == "__main__":
    main()
