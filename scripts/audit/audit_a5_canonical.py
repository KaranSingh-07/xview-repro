#!/usr/bin/env python
"""Task A5: Canonical 5-seed evaluation via ``xview.pipeline.run_evaluation`` at ``baseline-v1``.

Runs seeds 0..4 in parallel (max 5 workers, single-threaded BLAS per worker)
using ``xview.pipeline.run_evaluation`` and ``configs/default.yaml``, verifies
equivalence against Phase 2A ``per_query_seed_*.csv``, compares against
archived ``reports/audit/baseline/full_seed_*.csv``, and outputs
``canonical_numbers.json`` and ``canonical_comparison.md``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.blobs import load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.metrics import export_results_csv  # noqa: E402
from xview.pipeline import run_evaluation  # noqa: E402


def _trapz_auc(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    fn = getattr(np, "trapezoid", None)
    if fn is None:
        fn = np.trapz  # type: ignore[attr-defined]
    return float(fn(ys, xs))


def _worker_run_seed(args: tuple[int, str, str]) -> dict[str, Any]:
    seed, repo_str, out_dir_str = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"

    repo = Path(repo_str)
    out_dir = Path(out_dir_str)
    with open(repo / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(repo / "configs" / "conventions.yaml")

    run_cfg = copy.deepcopy(cfg)
    run_cfg["descriptors"]["seed"] = int(seed)
    run_cfg["pipeline"]["seed"] = int(seed)

    data_root = repo / run_cfg["dataset"]["root"]
    seq_f = SynthiaSeq(data_root, run_cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(data_root, run_cfg["pipeline"]["query_camera"])
    with open(repo / "reports" / ".seq_cache.pkl", "rb") as fh:
        seq_cache = pickle.load(fh)

    results, summary = run_evaluation(
        seq_f,
        seq_b,
        run_cfg,
        conv,
        seq_cache=seq_cache,
        measure_blob_time=False,
    )

    csv_path = out_dir / f"canonical_seed_{seed}.csv"
    export_results_csv(results, csv_path)

    errs = np.array([r.error_m for r in results], dtype=np.float64)
    s_arr = np.array([r.s for r in results], dtype=np.float64)
    inl_arr = np.array([r.n_inliers for r in results], dtype=np.int64)
    acc = np.isfinite(s_arr)
    t_L = float(run_cfg["evaluation"]["loc_thresh_m"])

    inl_p = np.asarray(summary["inlier_precision"], dtype=np.float64)
    inl_r = np.asarray(summary["inlier_recall"], dtype=np.float64)
    s_p = np.asarray(summary["precision"], dtype=np.float64)
    s_r = np.asarray(summary["recall"], dtype=np.float64)

    return {
        "seed": seed,
        "csv_path": str(csv_path),
        "n_queries": int(summary["n_queries"]),
        "db_vertices": int(summary["db_vertices"]),
        "db_edges": int(summary["db_edges"]),
        "accepted_fraction": float(summary["accepted_fraction"]),
        "unfiltered_acc_20m": float(np.mean(errs <= t_L)),
        "accepted_acc_20m": float(summary["success_at_d"][20]),
        "median_error_m": float(np.median(errs)),
        "mean_error_m": float(np.mean(errs)),
        "mean_q_vertices": float(np.mean([r.n_q_vertices for r in results])),
        "mean_matches": float(np.mean([r.n_matches for r in results])),
        "mean_inliers": float(np.mean(inl_arr)),
        "inlier_p_at_r020": float(summary["inlier_precision_at_recall"][0.2]),
        "inlier_p_at_r030": float(summary["inlier_precision_at_recall"][0.3]),
        "inlier_p_at_r040": float(summary["inlier_precision_at_recall"][0.4]),
        "inlier_pr_auc": _trapz_auc(inl_r, inl_p),
        "s_p_at_r020": float(summary["precision_at_recall"][0.2]),
        "s_p_at_r030": float(summary["precision_at_recall"][0.3]),
        "s_p_at_r040": float(summary["precision_at_recall"][0.4]),
        "s_pr_auc": _trapz_auc(s_r, s_p),
        "success_at_d": {str(k): float(v) for k, v in summary["success_at_d"].items()},
    }


def _read_csv_map(path: Path) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[int(row["j"])] = row
    return out


def _summarize_archived(paths: list[Path], t_L: float = 20.0) -> dict[str, Any]:
    from xview.metrics import pr_curve, pr_curve_inliers, precision_at_recall

    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    t_c_grid = np.asarray(cfg["evaluation"]["t_c_grid"], dtype=np.float64)

    per_seed = []
    for p in paths:
        m = _read_csv_map(p)
        js = sorted(m.keys())
        errs = np.array([float(m[j]["error_m"]) for j in js], dtype=np.float64)
        s_arr = np.array([float(m[j]["s"]) for j in js], dtype=np.float64)
        inls = np.array([int(m[j]["n_inliers"]) for j in js], dtype=np.int64)
        acc = np.isfinite(s_arr)
        valid_inl = inls[acc]
        tau_grid = np.unique(valid_inl)[::-1] if valid_inl.size else np.empty(0, dtype=np.int64)
        ip, ir, _ = pr_curve_inliers(errs, inls, s_arr, tau_grid, t_L=t_L)
        sp, sr, _ = pr_curve(errs, s_arr, t_c_grid, t_L=t_L)
        ip_map = dict(zip([0.2, 0.3, 0.4], precision_at_recall(ip, ir, [0.2, 0.3, 0.4]).tolist()))
        per_seed.append(
            {
                "path": str(p),
                "unfiltered_acc_20m": float(np.mean(errs <= t_L)),
                "accepted_acc_20m": float(np.mean(acc & (errs <= t_L))),
                "accepted_fraction": float(np.mean(acc)),
                "median_error_m": float(np.median(errs)),
                "inlier_p_at_r020": float(ip_map[0.2]),
                "inlier_p_at_r030": float(ip_map[0.3]),
                "inlier_p_at_r040": float(ip_map[0.4]),
                "inlier_pr_auc": _trapz_auc(ir, ip),
                "s_pr_auc": _trapz_auc(sr, sp),
            }
        )
    keys = [
        "unfiltered_acc_20m",
        "accepted_acc_20m",
        "accepted_fraction",
        "median_error_m",
        "inlier_p_at_r020",
        "inlier_p_at_r030",
        "inlier_p_at_r040",
        "inlier_pr_auc",
        "s_pr_auc",
    ]
    agg = {
        k: {
            "mean": float(np.mean([d[k] for d in per_seed])),
            "std": float(np.std([d[k] for d in per_seed], ddof=1)),
        }
        for k in keys
    }
    return {"per_seed": per_seed, "aggregate": agg}


def main() -> None:
    parser = argparse.ArgumentParser(description="Task A5 canonical 5-seed baseline-v1 run")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=_REPO / "results" / "reference")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [0, 1, 2, 3, 4]
    work = [(s, str(_REPO), str(args.out_dir)) for s in seeds]

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, 5)) as ex:
        seed_summaries = list(ex.map(_worker_run_seed, work))

    # Cross-check against Phase 2A per_query_seed_*.csv across all 5 seeds
    equiv_checks = []
    for s in seeds:
        can = _read_csv_map(args.out_dir / f"canonical_seed_{s}.csv")
        p2a = _read_csv_map(_REPO / "results" / "per_query" / f"per_query_seed_{s}.csv")
        js = sorted(can.keys())
        max_de = float(np.max([abs(float(can[j]["error_m"]) - float(p2a[j]["error_m"])) for j in js]))
        max_di = int(np.max([abs(int(can[j]["n_inliers"]) - int(p2a[j]["n_inliers"])) for j in js]))
        equiv_checks.append(
            {"seed": s, "n_j": len(js), "max_abs_diff_error_m": max_de, "max_abs_diff_n_inliers": max_di}
        )

    agg_keys = [
        "accepted_fraction",
        "unfiltered_acc_20m",
        "accepted_acc_20m",
        "median_error_m",
        "mean_error_m",
        "mean_q_vertices",
        "inlier_p_at_r020",
        "inlier_p_at_r030",
        "inlier_p_at_r040",
        "inlier_pr_auc",
        "s_p_at_r020",
        "s_pr_auc",
    ]
    canonical_agg = {}
    for k in agg_keys:
        vals = [d[k] for d in seed_summaries]
        canonical_agg[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    archived_paths = [_REPO / "reports" / "audit" / "baseline" / f"full_seed_{s}.csv" for s in seeds]
    if all(p.is_file() for p in archived_paths):
        archived = _summarize_archived(archived_paths)
    else:
        archived = {"per_seed": [], "aggregate": None}

    payload = {
        "task": "A5",
        "code_tag": "baseline-v1 (afc101b)",
        "entry_point": "xview.pipeline.run_evaluation",
        "seeds": seeds,
        "windows_per_seed": 872,
        "per_seed": seed_summaries,
        "aggregate": canonical_agg,
        "phase2a_equivalence_check": equiv_checks,
        "archived_1a1d522_baseline": archived,
    }
    json_path = args.out_dir / "canonical_numbers.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    md_lines = [
        "# Task A5: Canonical 5-Seed Numbers (`baseline-v1` vs. Archived `1a1d522`)",
        "",
        "- **Canonical entry point**: `xview.pipeline.run_evaluation` (stride=1, 872 windows/seed, seeds `0..4`)",
        "- **Config**: `configs/default.yaml` at `baseline-v1` (`classes.kept_ids = [2, 3, 4, 5, 6, 7, 8, 9]`, `V_db = 1210`, `E_db = 9102`)",
        "",
        "| Metric (mean ± std across seeds 0..4) | Archived `1a1d522` (`full_seed_*`) | Canonical `baseline-v1` (`run_evaluation`) |",
        "|---|---:|---:|",
    ]
    rows_spec = [
        ("Unfiltered `Acc@20m`", "unfiltered_acc_20m", True),
        ("Accepted `Acc@20m` (`success_at_d[20]`)", "accepted_acc_20m", True),
        ("Accepted fraction", "accepted_fraction", True),
        ("Median error (m)", "median_error_m", False),
        ("`n_inliers` P@R=0.20", "inlier_p_at_r020", True),
        ("`n_inliers` P@R=0.30", "inlier_p_at_r030", True),
        ("`n_inliers` P@R=0.40", "inlier_p_at_r040", True),
        ("`n_inliers` PR AUC", "inlier_pr_auc", False),
        ("`s` PR AUC", "s_pr_auc", False),
    ]
    for label, key, is_pct in rows_spec:
        c = canonical_agg[key]
        if is_pct:
            c_str = f"{c['mean']*100:.2f}% ± {c['std']*100:.2f}%"
        else:
            c_str = f"{c['mean']:.4f} ± {c['std']:.4f}"
        if archived["aggregate"] is not None:
            a = archived["aggregate"][key]
            a_str = f"{a['mean']*100:.2f}% ± {a['std']*100:.2f}%" if is_pct else f"{a['mean']:.4f} ± {a['std']:.4f}"
        else:
            a_str = "n/a (not present)"
        md_lines.append(f"| {label} | {a_str} | {c_str} |")

    md_lines.extend(
        [
            "",
            "## Equivalence Check vs. Phase 2A (`per_query_seed_0..4.csv`)",
            "",
            "| Seed | Windows | `max|Δerror_m|` | `max|Δn_inliers|` |",
            "|---:|---:|---:|---:|",
        ]
    )
    for eq in equiv_checks:
        md_lines.append(
            f"| {eq['seed']} | {eq['n_j']} | {eq['max_abs_diff_error_m']:.3e} | {eq['max_abs_diff_n_inliers']} |"
        )
    md_lines.append("")
    md_path = args.out_dir / "canonical_comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
