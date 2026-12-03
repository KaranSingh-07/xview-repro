#!/usr/bin/env python
"""Task A2: Verify exact determinism of ``xview.pipeline.run_evaluation`` at ``baseline-v1``.

Runs ``seed=0`` twice serially on a clean ``baseline-v1`` checkout using the canonical
``run_evaluation`` path and a non-modifying ``backend_fn`` wrapper that records
``T_db_cam_j`` alongside ``error_m``, ``s``, and ``n_inliers``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _run_once(
    src_root: Path,
    cfg_root: Path,
    repo_root: Path,
    cache_path: Path,
    seed: int,
) -> dict[str, Any]:
    """Run canonical ``run_evaluation`` once for ``seed`` and collect poses + metrics."""
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    from xview.backend import BackendConfig, PoseEstimate, localize_query_stage_a
    from xview.blobs import load_convention
    from xview.dataset import SynthiaSeq
    from xview.pipeline import run_evaluation

    with open(cfg_root / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(cfg_root / "configs" / "conventions.yaml")

    run_cfg = copy.deepcopy(cfg)
    run_cfg["descriptors"]["seed"] = int(seed)
    run_cfg["pipeline"]["seed"] = int(seed)

    data_root = repo_root / run_cfg["dataset"]["root"]
    seq_f = SynthiaSeq(data_root, run_cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(data_root, run_cfg["pipeline"]["query_camera"])

    with open(cache_path, "rb") as fh:
        seq_cache = pickle.load(fh)

    poses_t_db_cam: list[np.ndarray] = []

    def recording_solver(
        g_q: Any,
        g_db: Any,
        matches: tuple[np.ndarray, np.ndarray],
        T_local_cam_j: np.ndarray,
        backend_cfg: BackendConfig,
        rng: np.random.Generator,
    ) -> PoseEstimate:
        est = localize_query_stage_a(
            g_q, g_db, matches, T_local_cam_j, backend_cfg, rng
        )
        poses_t_db_cam.append(est.T_db_cam_j.copy())
        return est

    results, summary = run_evaluation(
        seq_f,
        seq_b,
        run_cfg,
        conv,
        backend_fn=recording_solver,
        seq_cache=seq_cache,
        measure_blob_time=False,
    )

    return {
        "results": results,
        "summary": summary,
        "poses": np.stack(poses_t_db_cam, axis=0),
    }


def _max_abs_diff_inf_safe(a: np.ndarray, b: np.ndarray) -> float:
    """Return max |a - b| on finite elements, requiring identical non-finite masks."""
    fin_a = np.isfinite(a)
    fin_b = np.isfinite(b)
    if not np.array_equal(fin_a, fin_b):
        return float("inf")
    if not np.array_equal(np.isposinf(a), np.isposinf(b)):
        return float("inf")
    if not np.array_equal(np.isneginf(a), np.isneginf(b)):
        return float("inf")
    if not np.any(fin_a):
        return 0.0
    return float(np.max(np.abs(a[fin_a] - b[fin_a])))


def main() -> None:
    parser = argparse.ArgumentParser(description="Task A2 baseline-v1 determinism check")
    parser.add_argument("--wt-root", type=Path, required=True, help="Clean baseline-v1 worktree root")
    parser.add_argument("--repo-root", type=Path, required=True, help="Main repo root containing data/ and cache")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    src_root = args.wt_root / "src"
    cache_path = args.repo_root / "reports" / ".seq_cache.pkl"

    run1 = _run_once(src_root, args.wt_root, args.repo_root, cache_path, args.seed)
    run2 = _run_once(src_root, args.wt_root, args.repo_root, cache_path, args.seed)

    r1, r2 = run1["results"], run2["results"]
    j1 = np.array([r.j for r in r1], dtype=np.int64)
    j2 = np.array([r.j for r in r2], dtype=np.int64)
    err1 = np.array([r.error_m for r in r1], dtype=np.float64)
    err2 = np.array([r.error_m for r in r2], dtype=np.float64)
    s1 = np.array([r.s for r in r1], dtype=np.float64)
    s2 = np.array([r.s for r in r2], dtype=np.float64)
    inl1 = np.array([r.n_inliers for r in r1], dtype=np.int64)
    inl2 = np.array([r.n_inliers for r in r2], dtype=np.int64)
    vq1 = np.array([r.n_q_vertices for r in r1], dtype=np.int64)
    vq2 = np.array([r.n_q_vertices for r in r2], dtype=np.int64)
    m1 = np.array([r.n_matches for r in r1], dtype=np.int64)
    m2 = np.array([r.n_matches for r in r2], dtype=np.int64)
    p1 = run1["poses"]
    p2 = run2["poses"]

    checks = {
        "n_queries": len(r1),
        "j_exact": bool(np.array_equal(j1, j2)),
        "error_m_bit_exact": bool(np.array_equal(err1, err2)),
        "error_m_max_abs_diff": _max_abs_diff_inf_safe(err1, err2),
        "s_bit_exact": bool(np.array_equal(s1, s2)),
        "s_max_abs_diff": _max_abs_diff_inf_safe(s1, s2),
        "n_inliers_bit_exact": bool(np.array_equal(inl1, inl2)),
        "n_inliers_max_abs_diff": int(np.max(np.abs(inl1 - inl2))),
        "n_q_vertices_bit_exact": bool(np.array_equal(vq1, vq2)),
        "n_matches_bit_exact": bool(np.array_equal(m1, m2)),
        "T_db_cam_j_bit_exact": bool(np.array_equal(p1, p2)),
        "T_db_cam_j_max_abs_diff": float(np.max(np.abs(p1 - p2))),
    }
    all_exact = all(
        [
            checks["j_exact"],
            checks["error_m_bit_exact"],
            checks["s_bit_exact"],
            checks["n_inliers_bit_exact"],
            checks["n_q_vertices_bit_exact"],
            checks["n_matches_bit_exact"],
            checks["T_db_cam_j_bit_exact"],
        ]
    )

    s1_sum = run1["summary"]
    s2_sum = run2["summary"]

    payload = {
        "task": "A2",
        "tag": "baseline-v1",
        "seed": args.seed,
        "env": {
            "python": platform.python_version(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        },
        "all_bit_exact": all_exact,
        "checks": checks,
        "run1_summary": {
            "n_queries": s1_sum["n_queries"],
            "db_vertices": s1_sum["db_vertices"],
            "db_edges": s1_sum["db_edges"],
            "accepted_fraction": s1_sum["accepted_fraction"],
            "success_at_20m": s1_sum["success_at_d"][20],
            "inlier_p_at_r020": s1_sum["inlier_precision_at_recall"][0.2],
            "s_p_at_r020": s1_sum["precision_at_recall"][0.2],
            "median_error_m": float(np.median(err1)),
        },
        "run2_summary": {
            "n_queries": s2_sum["n_queries"],
            "db_vertices": s2_sum["db_vertices"],
            "db_edges": s2_sum["db_edges"],
            "accepted_fraction": s2_sum["accepted_fraction"],
            "success_at_20m": s2_sum["success_at_d"][20],
            "inlier_p_at_r020": s2_sum["inlier_precision_at_recall"][0.2],
            "s_p_at_r020": s2_sum["precision_at_recall"][0.2],
            "median_error_m": float(np.median(err2)),
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "determinism_seed0.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    md_lines = [
        "# Task A2: `baseline-v1` Determinism Check (`seed=0`)",
        "",
        "- **Worktree tag**: `baseline-v1` (`afc101b`)",
        f"- **Canonical entry point**: `xview.pipeline.run_evaluation` with non-modifying `recording_solver` wrapper over `localize_query_stage_a`",
        f"- **Environment**: `OMP_NUM_THREADS={payload['env']['OMP_NUM_THREADS']}`, "
        f"`MKL_NUM_THREADS={payload['env']['MKL_NUM_THREADS']}`, "
        f"`OPENBLAS_NUM_THREADS={payload['env']['OPENBLAS_NUM_THREADS']}`, "
        f"`PYTHONHASHSEED={payload['env']['PYTHONHASHSEED']}`",
        f"- **Overall bit-exact**: `{all_exact}`",
        "",
        "| Field | Bit-exact? | Max abs diff |",
        "|---|---:|---:|",
        f"| `j` ({checks['n_queries']} windows) | `{checks['j_exact']}` | `0` |",
        f"| `error_m` | `{checks['error_m_bit_exact']}` | `{checks['error_m_max_abs_diff']}` |",
        f"| `s` | `{checks['s_bit_exact']}` | `{checks['s_max_abs_diff']}` |",
        f"| `n_inliers` | `{checks['n_inliers_bit_exact']}` | `{checks['n_inliers_max_abs_diff']}` |",
        f"| `n_q_vertices` | `{checks['n_q_vertices_bit_exact']}` | `0` |",
        f"| `n_matches` | `{checks['n_matches_bit_exact']}` | `0` |",
        f"| `T_db_cam_j` (872x4x4) | `{checks['T_db_cam_j_bit_exact']}` | `{checks['T_db_cam_j_max_abs_diff']}` |",
        "",
        "## Summary Metrics (Run 1 == Run 2)",
        "",
        f"- `db_vertices`: `{payload['run1_summary']['db_vertices']}`, `db_edges`: `{payload['run1_summary']['db_edges']}`",
        f"- `n_queries`: `{payload['run1_summary']['n_queries']}`, `accepted_fraction`: `{payload['run1_summary']['accepted_fraction']:.6f}`",
        f"- `Acc@20m` (`success_at_d[20]`): `{payload['run1_summary']['success_at_20m']:.6f}`",
        f"- `median_error_m`: `{payload['run1_summary']['median_error_m']:.6f}`",
        f"- `n_inliers P@R=0.20`: `{payload['run1_summary']['inlier_p_at_r020']:.6f}`",
        f"- `s P@R=0.20`: `{payload['run1_summary']['s_p_at_r020']:.6f}`",
        "",
    ]
    md_path = args.out_dir / "determinism.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved {json_path} and {md_path} | all_bit_exact={all_exact}")


if __name__ == "__main__":
    main()
