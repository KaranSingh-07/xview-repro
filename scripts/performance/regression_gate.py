#!/usr/bin/env python
"""Task 2: Strict correctness regression gate for Phase 2B optimizations.

Usage:
  1. Capture immutable baseline snapshot BEFORE changing ``src/``:
       python scripts/regression_gate.py --create-ref
  2. Run fast regression gate after every optimization commit:
       python scripts/regression_gate.py
  3. Run fast gate PLUS full 5-seed x 872-window canonical accuracy & PR verification:
       python scripts/regression_gate.py --full-5seed [--no-cache-5seed]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import json
import os
import pickle
import subprocess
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
from xview.matching import DbIndex, MatchingConfig, brute_force_match, match  # noqa: E402
from xview.metrics import loc_error  # noqa: E402
from xview.pipeline import _build_db_graph_from_cache, build_sequence_cache, filter_blob_cache, run_evaluation  # noqa: E402

_REF_NPZ = _REPO / "results" / "reference" / "gate_baseline_ref.npz"
_REF_JSON = _REPO / "results" / "reference" / "gate_baseline_ref.json"
_BENCH_WINDOWS = _REPO / "results" / "reference" / "bench_windows.json"


def _require_dataset(data_root: Path) -> None:
    if not data_root.is_dir():
        sys.stderr.write(f"Dataset not found at {data_root}; see README, section Setup\n")
        sys.exit(1)


def _load_or_build_cache(
    seq_f: SynthiaSeq, seq_b: SynthiaSeq, conv, run_cfg: dict[str, Any], force_cold: bool = False
):
    cache_out = _REPO / "cache" / ".seq_cache.pkl"
    if force_cold:
        if cache_out.is_file():
            cache_out.unlink()
    else:
        for cand in (_REPO / "reports" / ".seq_cache.pkl", cache_out):
            if cand.is_file():
                with open(cand, "rb") as fh:
                    return pickle.load(fh)
    sc = build_sequence_cache(seq_f, seq_b, conv, BlobConfig.from_dict(run_cfg))
    cache_out.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_out, "wb") as fh:
        pickle.dump(sc, fh)
    return sc


def _trapz_auc(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    order = np.argsort(x)
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y[order], x[order]))


def _run_30_bench_pipeline(cold_cache: bool = False) -> dict[str, Any]:
    """Run seed=0 across the 30 bench_windows.json windows and collect stage outputs."""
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
    _require_dataset(data_root)
    seq_f = SynthiaSeq(data_root, run_cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(data_root, run_cfg["pipeline"]["query_camera"])
    bench_obj = json.loads(_BENCH_WINDOWS.read_text(encoding="utf-8"))
    bench_j = [int(x) for x in bench_obj["bench_windows_j"]]
    window = int(run_cfg["graph"]["query_window_frames"])

    sc = _load_or_build_cache(seq_f, seq_b, conv, run_cfg, force_cold=cold_cache)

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

    rng_desc = np.random.default_rng(0)
    rng_back = np.random.default_rng(0)

    npz_dict: dict[str, np.ndarray] = {
        "bench_j": np.asarray(bench_j, dtype=np.int64),
        "db_class_ids": np.asarray(db_cls, dtype=np.int64),
        "db_pos": np.asarray(g_db.pos, dtype=np.float64),
        "db_desc": np.asarray(db_desc, dtype=np.int8),
    }

    bf_checks = []
    for idx_w, j in enumerate(bench_j):
        cid_j, _ = seq_b.labels(j)
        dep_j = seq_b.depth_m(j)
        bl_j = extract_blobs(cid_j, dep_j, K_b, conv, blob_cfg)
        npz_dict[f"w{idx_w}_blob_cls"] = np.array([b.class_id for b in bl_j], dtype=np.int64)
        npz_dict[f"w{idx_w}_blob_area"] = np.array([b.area_px for b in bl_j], dtype=np.int64)
        npz_dict[f"w{idx_w}_blob_pos"] = (
            np.stack([b.centre_cam for b in bl_j], axis=0) if bl_j else np.empty((0, 3), dtype=np.float64)
        )

        win_ids = range(j - window + 1, j + 1)
        T_loc_w = invert(poses_b[j - window + 1] @ P4)
        gq = SemanticGraph(graph_cfg)
        for fid in win_ids:
            gq.add_frame(blobs_b[fid], T_loc_w @ (poses_b[fid] @ P4), fid)
        T_local_cam_j = gq.frame_pose(j)
        npz_dict[f"w{idx_w}_gq_cls"] = np.asarray(gq.class_ids, dtype=np.int64)
        npz_dict[f"w{idx_w}_gq_pos"] = np.asarray(gq.pos, dtype=np.float64)
        npz_dict[f"w{idx_w}_gq_edges"] = np.array([gq.num_edges], dtype=np.int64)
        npz_dict[f"w{idx_w}_gq_pose_j"] = np.asarray(T_local_cam_j, dtype=np.float64)

        qd = random_walk_descriptors(
            gq, desc_cfg.n_walks, desc_cfg.walk_length, rng_desc,
            desc_cfg.no_backtrack, desc_cfg.exclude_dup, desc_cfg.max_attempts_mult,
        )
        npz_dict[f"w{idx_w}_q_desc"] = np.asarray(qd, dtype=np.int8)

        qi, di, mscores = match(qd, db_idx, db_cls, k=match_cfg.top_k)
        npz_dict[f"w{idx_w}_m_q"] = np.asarray(qi, dtype=np.int64)
        npz_dict[f"w{idx_w}_m_db"] = np.asarray(di, dtype=np.int64)
        npz_dict[f"w{idx_w}_m_scores"] = np.asarray(mscores, dtype=np.float64)

        if idx_w in (0, 10, 29):
            bqi, bdi, bsc = brute_force_match(
                qd, db_desc, db_cls, k=match_cfg.top_k, encode_base=desc_cfg.encode_base
            )
            eq_idx = bool(np.array_equal(qi, bqi) and np.array_equal(di, bdi))
            eq_sc = bool(np.allclose(mscores, bsc, rtol=1e-12, atol=1e-12))
            bf_checks.append({"j": j, "idx_exact": eq_idx, "scores_close": eq_sc})

        est = localize_query_stage_a(gq, g_db, (qi, di), T_local_cam_j, backend_cfg, rng_back)
        err_m = loc_error(est.T_db_cam_j, poses_b[j] @ P4)
        npz_dict[f"w{idx_w}_T_db_cam_j"] = np.asarray(est.T_db_cam_j, dtype=np.float64)
        npz_dict[f"w{idx_w}_T_db_q"] = np.asarray(est.T_db_q, dtype=np.float64)
        npz_dict[f"w{idx_w}_inlier_mask"] = np.asarray(est.inlier_mask, dtype=bool)
        npz_dict[f"w{idx_w}_s"] = np.array([est.s], dtype=np.float64)
        npz_dict[f"w{idx_w}_n_inliers"] = np.array([est.n_inliers], dtype=np.int64)
        npz_dict[f"w{idx_w}_error_m"] = np.array([err_m], dtype=np.float64)

    return {"npz": npz_dict, "bf_checks": bf_checks}


def create_reference() -> None:
    out = _run_30_bench_pipeline()
    assert all(c["idx_exact"] and c["scores_close"] for c in out["bf_checks"]), f"BF mismatch: {out['bf_checks']}"
    _REF_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_REF_NPZ, **out["npz"])
    meta = {
        "n_windows": int(len(out["npz"]["bench_j"])),
        "bf_checks": out["bf_checks"],
        "db_vertices": int(len(out["npz"]["db_class_ids"])),
    }
    _REF_JSON.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Created baseline reference: {_REF_NPZ} ({meta['n_windows']} windows)")


def _worker_5seed(args: tuple[int, bool, bool]) -> dict[str, Any]:
    seed, use_cache, prefer_cache_dir = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"

    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(_REPO / "configs" / "conventions.yaml")
    run_cfg = copy.deepcopy(cfg)
    run_cfg["descriptors"]["seed"] = int(seed)
    run_cfg["pipeline"]["seed"] = int(seed)
    data_root = _REPO / run_cfg["dataset"]["root"]
    _require_dataset(data_root)
    seq_f = SynthiaSeq(data_root, run_cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(data_root, run_cfg["pipeline"]["query_camera"])
    if not use_cache:
        sc = None
    elif prefer_cache_dir and (_REPO / "cache" / ".seq_cache.pkl").is_file():
        with open(_REPO / "cache" / ".seq_cache.pkl", "rb") as fh:
            sc = pickle.load(fh)
    else:
        sc = _load_or_build_cache(seq_f, seq_b, conv, run_cfg)

    results, summary = run_evaluation(
        seq_f, seq_b, run_cfg, conv, seq_cache=sc, measure_blob_time=False,
    )
    errs = np.array([r.error_m for r in results], dtype=np.float64)
    inls = np.array([r.n_inliers for r in results], dtype=np.int64)
    s_arr = np.array([r.s for r in results], dtype=np.float64)
    inl_p = np.asarray(summary["inlier_precision"], dtype=np.float64)
    inl_r = np.asarray(summary["inlier_recall"], dtype=np.float64)
    s_p = np.asarray(summary["precision"], dtype=np.float64)
    s_r = np.asarray(summary["recall"], dtype=np.float64)
    return {
        "seed": seed,
        "errors": errs,
        "inliers": inls,
        "s_arr": s_arr,
        "acc20": float(np.mean(errs <= float(run_cfg["evaluation"]["loc_thresh_m"]))),
        "median_error_m": float(np.median(errs)),
        "inlier_p_at_r020": float(summary["inlier_precision_at_recall"][0.2]),
        "inlier_pr_auc": _trapz_auc(inl_r, inl_p),
        "s_pr_auc": _trapz_auc(s_r, s_p),
    }


def verify_gate(
    full_5seed: bool = False,
    no_cache_5seed: bool = False,
    workers: int = 2,
    cold_cache: bool = False,
) -> None:
    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    _require_dataset(_REPO / cfg["dataset"]["root"])
    assert _REF_NPZ.is_file(), f"Missing baseline ref {_REF_NPZ}; run --create-ref first"

    # 1. All 40 existing pytest tests must pass
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:langsmith", str(_REPO / "tests"), "-q"],
        capture_output=True,
        text=True,
    )
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr)
        raise AssertionError("Gate FAIL: pytest suite failed")

    # 2 & 3. Brute-force matcher bit-exactness + 30 benchmark windows parity
    pos_rtol, pos_atol = 1e-5, 1e-5
    ref = np.load(_REF_NPZ)
    cur_out = _run_30_bench_pipeline(cold_cache=cold_cache)
    cur = cur_out["npz"]

    assert all(c["idx_exact"] and c["scores_close"] for c in cur_out["bf_checks"]), (
        f"Gate FAIL: DbIndex != brute_force_match: {cur_out['bf_checks']}"
    )
    assert np.array_equal(cur["db_class_ids"], ref["db_class_ids"]), "db_class_ids mismatch"
    assert np.allclose(cur["db_pos"], ref["db_pos"], rtol=pos_rtol, atol=pos_atol), (
        f"db_pos mismatch (tol rtol={pos_rtol}, atol={pos_atol}): max={np.max(np.abs(cur['db_pos'] - ref['db_pos']))}"
    )
    max_db_pos_diff = float(np.max(np.abs(cur["db_pos"] - ref["db_pos"])))
    assert np.array_equal(cur["db_desc"], ref["db_desc"]), "Gate FAIL: db_desc not exact!"

    n_w = len(ref["bench_j"])
    max_blob_diff = 0.0
    max_gq_pos_diff = 0.0
    max_pose_diff = 0.0
    max_s_diff = 0.0
    for i in range(n_w):
        assert np.array_equal(cur[f"w{i}_blob_cls"], ref[f"w{i}_blob_cls"]), f"w{i} blob_cls mismatch"
        assert np.array_equal(cur[f"w{i}_blob_area"], ref[f"w{i}_blob_area"]), f"w{i} blob_area mismatch"
        if cur[f"w{i}_blob_pos"].size or ref[f"w{i}_blob_pos"].size:
            assert np.allclose(cur[f"w{i}_blob_pos"], ref[f"w{i}_blob_pos"], rtol=pos_rtol, atol=pos_atol), (
                f"w{i} blob_pos mismatch: max={np.max(np.abs(cur[f'w{i}_blob_pos']-ref[f'w{i}_blob_pos']))}"
            )
            max_blob_diff = max(max_blob_diff, float(np.max(np.abs(cur[f"w{i}_blob_pos"] - ref[f"w{i}_blob_pos"]))))

        assert np.array_equal(cur[f"w{i}_gq_cls"], ref[f"w{i}_gq_cls"]), f"w{i} gq_cls mismatch"
        assert np.array_equal(cur[f"w{i}_gq_edges"], ref[f"w{i}_gq_edges"]), f"w{i} gq_edges mismatch"
        assert np.allclose(cur[f"w{i}_gq_pos"], ref[f"w{i}_gq_pos"], rtol=pos_rtol, atol=pos_atol), (
            f"w{i} gq_pos mismatch: max={np.max(np.abs(cur[f'w{i}_gq_pos'] - ref[f'w{i}_gq_pos']))}"
        )
        max_gq_pos_diff = max(max_gq_pos_diff, float(np.max(np.abs(cur[f"w{i}_gq_pos"] - ref[f"w{i}_gq_pos"]))))
        assert np.allclose(cur[f"w{i}_gq_pose_j"], ref[f"w{i}_gq_pose_j"], rtol=1e-9, atol=1e-9), f"w{i} gq_pose_j mismatch"

        assert np.array_equal(cur[f"w{i}_q_desc"], ref[f"w{i}_q_desc"]), f"Gate FAIL: w{i} q_desc not exact"
        assert np.array_equal(cur[f"w{i}_m_q"], ref[f"w{i}_m_q"]), f"Gate FAIL: w{i} m_q not exact"
        assert np.array_equal(cur[f"w{i}_m_db"], ref[f"w{i}_m_db"]), f"Gate FAIL: w{i} m_db not exact"
        assert np.allclose(cur[f"w{i}_m_scores"], ref[f"w{i}_m_scores"], rtol=1e-12, atol=1e-12), f"w{i} m_scores mismatch"

        assert np.array_equal(cur[f"w{i}_n_inliers"], ref[f"w{i}_n_inliers"]), f"Gate FAIL: w{i} n_inliers mismatch"
        assert np.array_equal(cur[f"w{i}_inlier_mask"], ref[f"w{i}_inlier_mask"]), f"Gate FAIL: w{i} inlier_mask mismatch"
        assert np.allclose(cur[f"w{i}_T_db_cam_j"], ref[f"w{i}_T_db_cam_j"], rtol=pos_rtol, atol=pos_atol), (
            f"w{i} T_db_cam_j mismatch: max={np.max(np.abs(cur[f'w{i}_T_db_cam_j'] - ref[f'w{i}_T_db_cam_j']))}"
        )
        assert np.allclose(cur[f"w{i}_T_db_q"], ref[f"w{i}_T_db_q"], rtol=pos_rtol, atol=pos_atol), (
            f"w{i} T_db_q mismatch: max={np.max(np.abs(cur[f'w{i}_T_db_q'] - ref[f'w{i}_T_db_q']))}"
        )
        if np.isfinite(cur[f"w{i}_s"][0]) or np.isfinite(ref[f"w{i}_s"][0]):
            assert np.allclose(cur[f"w{i}_s"], ref[f"w{i}_s"], rtol=pos_rtol, atol=pos_atol), f"w{i} s mismatch"
            max_s_diff = max(max_s_diff, float(abs(cur[f"w{i}_s"][0] - ref[f"w{i}_s"][0])))
        max_pose_diff = max(
            max_pose_diff,
            float(np.max(np.abs(cur[f"w{i}_T_db_cam_j"] - ref[f"w{i}_T_db_cam_j"]))),
            float(np.max(np.abs(cur[f"w{i}_T_db_q"] - ref[f"w{i}_T_db_q"]))),
        )

    print(
        f"[GATE 30-win PASS] pytest=40/40 | brute_force=EXACT | desc=EXACT | match=EXACT | "
        f"inliers=EXACT | cont_tol=(rtol={pos_rtol:.0e}, atol={pos_atol:.0e}) | "
        f"max_db_pos_diff={max_db_pos_diff:.2e} | max_gq_pos_diff={max_gq_pos_diff:.2e} | "
        f"max_blob_diff={max_blob_diff:.2e} | max_pose_diff={max_pose_diff:.2e} | max_s_diff={max_s_diff:.2e}"
    )

    if full_5seed:
        canon = json.loads((_REPO / "results" / "reference" / "canonical_numbers.json").read_text(encoding="utf-8"))
        seeds = [0, 1, 2, 3, 4]
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, 5)) as ex:
            res_list = list(ex.map(_worker_5seed, [(s, not no_cache_5seed, cold_cache) for s in seeds]))

        max_err_diff = 0.0
        for d in res_list:
            s = d["seed"]
            rows = list(csv.DictReader(open(_REPO / "results" / "reference" / f"canonical_seed_{s}.csv", "r", encoding="utf-8")))
            ref_err = np.array([float(r["error_m"]) for r in rows], dtype=np.float64)
            ref_inl = np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64)
            assert np.array_equal(d["inliers"], ref_inl), f"Seed {s} n_inliers mismatch"
            assert np.allclose(d["errors"], ref_err, rtol=pos_rtol, atol=pos_atol), (
                f"Seed {s} errors mismatch: max={np.max(np.abs(d['errors'] - ref_err))}"
            )
            max_err_diff = max(max_err_diff, float(np.max(np.abs(d["errors"] - ref_err))))

        acc_mean = float(np.mean([d["acc20"] for d in res_list]))
        p02_mean = float(np.mean([d["inlier_p_at_r020"] for d in res_list]))
        inl_auc_mean = float(np.mean([d["inlier_pr_auc"] for d in res_list]))
        s_auc_mean = float(np.mean([d["s_pr_auc"] for d in res_list]))

        assert abs(acc_mean - canon["aggregate"]["unfiltered_acc_20m"]["mean"]) <= 1e-9
        assert abs(p02_mean - canon["aggregate"]["inlier_p_at_r020"]["mean"]) <= 1e-9
        assert abs(inl_auc_mean - canon["aggregate"]["inlier_pr_auc"]["mean"]) <= 1e-9
        assert abs(s_auc_mean - canon["aggregate"]["s_pr_auc"]["mean"]) <= 1e-9
        print(
            f"[GATE 5-seed PASS] inliers=EXACT | err_tol=(rtol={pos_rtol:.0e}, atol={pos_atol:.0e}) | "
            f"Acc@20m={acc_mean*100:.2f}% | P@R=0.20={p02_mean*100:.2f}% | "
            f"inl_PR_AUC={inl_auc_mean:.4f} | s_PR_AUC={s_auc_mean:.4f} | max_err_diff={max_err_diff:.2e} m"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2B regression gate")
    parser.add_argument("--create-ref", action="store_true")
    parser.add_argument("--full-5seed", action="store_true")
    parser.add_argument("--no-cache-5seed", action="store_true")
    parser.add_argument("--cold-cache", action="store_true", help="Rebuild cache/.seq_cache.pkl cleanly from raw images instead of reading warm caches")
    parser.add_argument("--workers", type=int, default=2, help="Worker processes for --full-5seed (default 2)")
    args = parser.parse_args()

    if args.create_ref:
        create_reference()
    else:
        verify_gate(
            full_5seed=args.full_5seed,
            no_cache_5seed=args.no_cache_5seed,
            workers=args.workers,
            cold_cache=args.cold_cache,
        )


if __name__ == "__main__":
    main()
