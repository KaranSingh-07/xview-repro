#!/usr/bin/env python
"""Task A3: Cross-script & cross-commit seed=0 comparison and stage-by-stage trace.

Subcommands:
  --mode run-seed : Run canonical ``xview.pipeline.run_evaluation`` for a target
      checkout (``--wt-root``) and optional ``--kept-ids`` override, saving
      per-query stage metrics (``G_db``, ``G_q``, matches hash, RANSAC ``s``,
      GN ``s``, translations, ``error_m``) and summary JSON.
  --mode analyze  : Compare:
      1. ``reports/audit/baseline/full_seed_0.csv`` (1a1d522) vs fresh ``1a1d522``
         ``run_evaluation`` (verify exact match).
      2. ``reports/audit/q3/per_query_seed_0.csv`` (Phase 2A) vs fresh ``baseline-v1``
         ``run_evaluation`` (verify exact cross-script match).
      3. Full 2x2 factorial decomposition on ``seed=0`` across
         (``1a1d522`` GN mean vs ``baseline-v1`` GN init) x (``kept=[2..8,15]`` vs ``kept=[2..8,9]``).
      4. Stage-by-stage trace of >=25 differing windows.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _max_abs_diff_inf_safe(a: np.ndarray, b: np.ndarray) -> float:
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


def run_seed_mode(
    wt_root: Path,
    repo_root: Path,
    seed: int,
    kept_ids: list[int] | None,
    out_csv: Path,
    out_json: Path,
) -> None:
    src_root = wt_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    from xview.backend import (  # noqa: E402
        BackendConfig,
        PoseEstimate,
        ransac_rigid,
        refine_gauss_newton,
    )
    from xview.blobs import load_convention  # noqa: E402
    from xview.dataset import SynthiaSeq  # noqa: E402
    from xview.pipeline import run_evaluation  # noqa: E402

    with open(wt_root / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(wt_root / "configs" / "conventions.yaml")

    run_cfg = copy.deepcopy(cfg)
    run_cfg["descriptors"]["seed"] = int(seed)
    run_cfg["pipeline"]["seed"] = int(seed)
    if kept_ids is not None:
        run_cfg["classes"]["kept_ids"] = [int(x) for x in kept_ids]

    data_root = repo_root / run_cfg["dataset"]["root"]
    seq_f = SynthiaSeq(data_root, run_cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(data_root, run_cfg["pipeline"]["query_camera"])
    with open(repo_root / "reports" / ".seq_cache.pkl", "rb") as fh:
        seq_cache = pickle.load(fh)

    stage_records: list[dict[str, Any]] = []

    def tracing_stage_a(
        g_q: Any,
        g_db: Any,
        pairs: tuple[np.ndarray, np.ndarray],
        T_local_cam_j: np.ndarray,
        b_cfg: BackendConfig,
        rng: np.random.Generator,
    ) -> PoseEstimate:
        q_pos = g_q.pos
        db_pos = g_db.pos
        q_idx, db_idx = pairs
        h = hashlib.sha1()
        h.update(np.asarray(q_idx, dtype=np.int64).tobytes())
        h.update(np.asarray(db_idx, dtype=np.int64).tobytes())
        matches_sha1 = h.hexdigest()[:16]

        T_ransac, inlier_mask, s_ransac = ransac_rigid(q_pos, db_pos, pairs, b_cfg, rng)
        n_inl = int(inlier_mask.sum())
        if n_inl < 3 or not np.isfinite(s_ransac):
            T_db_q = np.eye(4, dtype=np.float64)
            s_final = float("inf")
        else:
            T_db_q, s_final = refine_gauss_newton(
                q_pos, db_pos, pairs, inlier_mask, T_ransac, b_cfg,
            )
        T_db_cam_j = T_db_q @ np.asarray(T_local_cam_j, dtype=np.float64)
        stage_records.append(
            {
                "db_vertices": int(g_db.num_vertices),
                "db_edges": int(g_db.num_edges),
                "n_q_edges": int(g_q.num_edges),
                "matches_sha1": matches_sha1,
                "ransac_s": float(s_ransac),
                "t_ransac_x": float(T_ransac[0, 3]),
                "t_ransac_y": float(T_ransac[1, 3]),
                "t_ransac_z": float(T_ransac[2, 3]),
                "t_gn_x": float(T_db_q[0, 3]),
                "t_gn_y": float(T_db_q[1, 3]),
                "t_gn_z": float(T_db_q[2, 3]),
                "t_cam_x": float(T_db_cam_j[0, 3]),
                "t_cam_y": float(T_db_cam_j[1, 3]),
                "t_cam_z": float(T_db_cam_j[2, 3]),
            }
        )
        return PoseEstimate(
            T_db_cam_j=T_db_cam_j,
            T_db_q=T_db_q,
            inlier_mask=inlier_mask,
            s=s_final,
            n_inliers=n_inl,
        )

    results, summary = run_evaluation(
        seq_f,
        seq_b,
        run_cfg,
        conv,
        backend_fn=tracing_stage_a,
        seq_cache=seq_cache,
        measure_blob_time=False,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for res, st in zip(results, stage_records):
        row = {
            "j": int(res.j),
            "db_vertices": st["db_vertices"],
            "db_edges": st["db_edges"],
            "n_q_vertices": int(res.n_q_vertices),
            "n_q_edges": st["n_q_edges"],
            "n_matches": int(res.n_matches),
            "matches_sha1": st["matches_sha1"],
            "n_inliers": int(res.n_inliers),
            "ransac_s": st["ransac_s"],
            "s": float(res.s),
            "error_m": float(res.error_m),
            "t_ransac_x": st["t_ransac_x"],
            "t_ransac_y": st["t_ransac_y"],
            "t_ransac_z": st["t_ransac_z"],
            "t_gn_x": st["t_gn_x"],
            "t_gn_y": st["t_gn_y"],
            "t_gn_z": st["t_gn_z"],
            "t_cam_x": st["t_cam_x"],
            "t_cam_y": st["t_cam_y"],
            "t_cam_z": st["t_cam_z"],
        }
        rows.append(row)

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    errs = np.array([r.error_m for r in results], dtype=np.float64)
    s_vals = np.array([r.s for r in results], dtype=np.float64)
    inl_vals = np.array([r.n_inliers for r in results], dtype=np.int64)
    acc = np.isfinite(s_vals)

    if "inlier_precision" in summary:
        inl_p = np.asarray(summary["inlier_precision"], dtype=np.float64)
        inl_r = np.asarray(summary["inlier_recall"], dtype=np.float64)
        inl_p_r020 = float(summary["inlier_precision_at_recall"][0.2])
        inl_p_r030 = float(summary["inlier_precision_at_recall"][0.3])
        inl_p_r040 = float(summary["inlier_precision_at_recall"][0.4])
    else:
        # 1a1d522 summary lacks pr_curve_inliers; compute exact discrete inlier PR curve here
        t_L = float(summary["t_L_m"])
        valid_inl = inl_vals[acc]
        tau_grid = np.unique(valid_inl)[::-1] if valid_inl.size else np.empty(0, dtype=np.int64)
        total_pos = int(np.sum(errs <= t_L))
        ps, rs = [], []
        for tau in tau_grid:
            sel = acc & (inl_vals >= tau)
            tp = int(np.sum(sel & (errs <= t_L)))
            n_sel = int(np.sum(sel))
            ps.append(tp / n_sel if n_sel > 0 else 1.0)
            rs.append(tp / total_pos if total_pos > 0 else 0.0)
        inl_p = np.asarray(ps, dtype=np.float64)
        inl_r = np.asarray(rs, dtype=np.float64)
        from xview.metrics import precision_at_recall
        p_map = dict(zip([0.2, 0.3, 0.4], precision_at_recall(inl_p, inl_r, [0.2, 0.3, 0.4]).tolist()))
        inl_p_r020 = float(p_map[0.2])
        inl_p_r030 = float(p_map[0.3])
        inl_p_r040 = float(p_map[0.4])

    s_p = np.asarray(summary["precision"], dtype=np.float64)
    s_r = np.asarray(summary["recall"], dtype=np.float64)

    out_summary = {
        "wt_root": str(wt_root),
        "seed": seed,
        "kept_ids": [int(x) for x in run_cfg["classes"]["kept_ids"]],
        "n_queries": int(summary["n_queries"]),
        "db_vertices": int(summary["db_vertices"]),
        "db_edges": int(summary["db_edges"]),
        "accepted_fraction": float(summary["accepted_fraction"]),
        "success_at_20m": float(summary["success_at_d"][20]),
        "median_error_m": float(np.median(errs)),
        "inlier_p_at_r020": inl_p_r020,
        "inlier_p_at_r030": inl_p_r030,
        "inlier_p_at_r040": inl_p_r040,
        "inlier_pr_auc": _trapz_auc(inl_r, inl_p),
        "s_p_at_r020": float(summary["precision_at_recall"][0.2]),
        "s_pr_auc": _trapz_auc(s_r, s_p),
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(out_summary, fh, indent=2)
    print(
        f"Saved {out_csv.name}: Acc@20m={out_summary['success_at_20m']:.4f}, "
        f"inlier P@R=0.20={out_summary['inlier_p_at_r020']:.4f}, V_db={out_summary['db_vertices']}"
    )


def _read_csv_by_j(path: Path) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[int(row["j"])] = row
    return out


def _compare_pair(name: str, a_path: Path, b_path: Path) -> dict[str, Any]:
    a = _read_csv_by_j(a_path)
    b = _read_csv_by_j(b_path)
    js = sorted(set(a.keys()) & set(b.keys()))
    ea = np.array([float(a[j]["error_m"]) for j in js], dtype=np.float64)
    eb = np.array([float(b[j]["error_m"]) for j in js], dtype=np.float64)
    sa = np.array([float(a[j]["s"]) for j in js], dtype=np.float64)
    sb = np.array([float(b[j]["s"]) for j in js], dtype=np.float64)
    ia = np.array([int(a[j]["n_inliers"]) for j in js], dtype=np.int64)
    ib = np.array([int(b[j]["n_inliers"]) for j in js], dtype=np.int64)
    va = np.array([int(a[j]["n_q_vertices"]) for j in js], dtype=np.int64)
    vb = np.array([int(b[j]["n_q_vertices"]) for j in js], dtype=np.int64)
    ma = np.array([int(a[j]["n_matches"]) for j in js], dtype=np.int64)
    mb = np.array([int(b[j]["n_matches"]) for j in js], dtype=np.int64)

    n_err_diff = int(np.sum(np.abs(ea - eb) > 1e-12))
    n_inl_diff = int(np.sum(ia != ib))
    n_v_diff = int(np.sum(va != vb))
    n_m_diff = int(np.sum(ma != mb))
    acc_a = float(np.mean(ea <= 20.0))
    acc_b = float(np.mean(eb <= 20.0))
    corr_err = float(np.corrcoef(ea, eb)[0, 1])
    both_ok = int(np.sum((ea <= 20.0) & (eb <= 20.0)))
    only_a = int(np.sum((ea <= 20.0) & (eb > 20.0)))
    only_b = int(np.sum((ea > 20.0) & (eb <= 20.0)))

    return {
        "name": name,
        "file_a": str(a_path),
        "file_b": str(b_path),
        "n_common_j": len(js),
        "identical_all": bool(
            np.array_equal(ea, eb)
            and _max_abs_diff_inf_safe(sa, sb) == 0.0
            and np.array_equal(ia, ib)
            and np.array_equal(va, vb)
            and np.array_equal(ma, mb)
        ),
        "max_abs_diff_error_m": float(np.max(np.abs(ea - eb))),
        "max_abs_diff_s": _max_abs_diff_inf_safe(sa, sb),
        "max_abs_diff_n_inliers": int(np.max(np.abs(ia - ib))),
        "n_windows_error_diff_gt_1e12": n_err_diff,
        "n_windows_inliers_diff": n_inl_diff,
        "n_windows_vertices_diff": n_v_diff,
        "n_windows_matches_diff": n_m_diff,
        "acc20_a": acc_a,
        "acc20_b": acc_b,
        "pearson_r_error": corr_err,
        "confusion_20m": {"both_correct": both_ok, "only_a_correct": only_a, "only_b_correct": only_b},
    }


def analyze_mode(repo_root: Path, recon_dir: Path) -> None:
    full0 = repo_root / "reports" / "audit" / "baseline" / "full_seed_0.csv"
    pq0 = repo_root / "results" / "per_query" / "per_query_seed_0.csv"

    r_1a1_k15 = recon_dir / "seed0_1a1d522_kept15.csv"
    r_1a1_k9 = recon_dir / "seed0_1a1d522_kept9.csv"
    r_bv1_k15 = recon_dir / "seed0_bv1_kept15.csv"
    r_bv1_k9 = recon_dir / "seed0_bv1_kept9.csv"

    candidate_pairs = [
        ("full_seed_0 (baseline) vs 1a1d522 run_evaluation", full0, r_1a1_k15),
        ("per_query_seed_0 vs baseline-v1 run_evaluation", pq0, r_bv1_k9),
        ("full_seed_0 (1a1d522) vs per_query_seed_0 (baseline-v1)", full0, pq0),
        ("1a1d522_kept15 vs 1a1d522_kept9 (class ID effect only)", r_1a1_k15, r_1a1_k9),
        ("1a1d522_kept15 vs bv1_kept15 (GN init fix effect only)", r_1a1_k15, r_bv1_k15),
        ("1a1d522_kept9 vs bv1_kept9 (GN init fix on kept9)", r_1a1_k9, r_bv1_k9),
        ("bv1_kept15 vs bv1_kept9 (class ID effect on fixed GN)", r_bv1_k15, r_bv1_k9),
    ]
    comparisons = [_compare_pair(n, a, b) for n, a, b in candidate_pairs if a.is_file() and b.is_file()]

    # Trace >=25 differing windows between 1a1d522 and baseline-v1
    d_old = _read_csv_by_j(r_1a1_k15)
    d_old_k9 = _read_csv_by_j(r_1a1_k9)
    d_new_k15 = _read_csv_by_j(r_bv1_k15)
    d_new = _read_csv_by_j(r_bv1_k9)
    js_all = sorted(d_old.keys())

    # Pick first 25 windows where error_m changed by > 1.0 m between old and new
    diff_js = [
        j for j in js_all
        if abs(float(d_old[j]["error_m"]) - float(d_new[j]["error_m"])) > 1.0
    ][:25]

    trace_rows: list[dict[str, Any]] = []
    for j in diff_js:
        o = d_old[j]
        ok9 = d_old_k9[j]
        nk15 = d_new_k15[j]
        n = d_new[j]
        trace_rows.append(
            {
                "j": j,
                "old_db_V": int(o["db_vertices"]),
                "new_db_V": int(n["db_vertices"]),
                "old_q_V": int(o["n_q_vertices"]),
                "new_q_V": int(n["n_q_vertices"]),
                "old_matches": int(o["n_matches"]),
                "new_matches": int(n["n_matches"]),
                "matches_identical": o["matches_sha1"] == n["matches_sha1"],
                "old_inliers": int(o["n_inliers"]),
                "new_inliers": int(n["n_inliers"]),
                "old_ransac_s": float(o["ransac_s"]),
                "new_ransac_s": float(n["ransac_s"]),
                "old_gn_s": float(o["s"]),
                "gn_only_s": float(nk15["s"]),
                "new_gn_s": float(n["s"]),
                "old_err_m": float(o["error_m"]),
                "kept9_oldgn_err_m": float(ok9["error_m"]),
                "kept15_newgn_err_m": float(nk15["error_m"]),
                "new_err_m": float(n["error_m"]),
            }
        )

    trace_csv = recon_dir / "stage_trace_25_windows.csv"
    with open(trace_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trace_rows[0].keys()))
        w.writeheader()
        w.writerows(trace_rows)

    summaries = {}
    for tag in ("1a1d522_kept15", "1a1d522_kept9", "bv1_kept15", "bv1_kept9"):
        sp = recon_dir / f"seed0_{tag}_summary.json"
        if sp.is_file():
            with open(sp, "r", encoding="utf-8") as fh:
                summaries[tag] = json.load(fh)
        else:
            cp = recon_dir / f"seed0_{tag}.csv"
            rows_d = _read_csv_by_j(cp)
            js = sorted(rows_d.keys())
            errs = np.array([float(rows_d[j]["error_m"]) for j in js], dtype=np.float64)
            s_vals = np.array([float(rows_d[j]["s"]) for j in js], dtype=np.float64)
            inls = np.array([int(rows_d[j]["n_inliers"]) for j in js], dtype=np.int64)
            acc = np.isfinite(s_vals)
            db_v = int(rows_d[js[0]]["db_vertices"])
            db_e = int(rows_d[js[0]]["db_edges"])
            src_root = repo_root / "src"
            if str(src_root) not in sys.path:
                sys.path.insert(0, str(src_root))
            from xview.metrics import pr_curve, pr_curve_inliers, precision_at_recall
            with open(repo_root / "configs" / "default.yaml", "r", encoding="utf-8") as yfh:
                dcfg = yaml.safe_load(yfh)
            t_L = float(dcfg["evaluation"]["loc_thresh_m"])
            t_c_grid = np.asarray(dcfg["evaluation"]["t_c_grid"], dtype=np.float64)
            sp_c, sr_c, _ = pr_curve(errs, s_vals, t_c_grid, t_L=t_L)
            valid_inl = inls[acc]
            tau_grid = np.unique(valid_inl)[::-1] if valid_inl.size else np.empty(0, dtype=np.int64)
            ip_c, ir_c, _ = pr_curve_inliers(errs, inls, s_vals, tau_grid, t_L=t_L)
            ip_map = dict(zip([0.2, 0.3, 0.4], precision_at_recall(ip_c, ir_c, [0.2, 0.3, 0.4]).tolist()))
            sp_map = dict(zip([0.2, 0.3, 0.4], precision_at_recall(sp_c, sr_c, [0.2, 0.3, 0.4]).tolist()))
            summaries[tag] = {
                "wt_root": "csv_derived",
                "seed": 0,
                "kept_ids": [2, 3, 4, 5, 6, 7, 8, 15] if "kept15" in tag else [2, 3, 4, 5, 6, 7, 8, 9],
                "n_queries": len(js),
                "db_vertices": db_v,
                "db_edges": db_e,
                "accepted_fraction": float(np.mean(acc)),
                "success_at_20m": float(np.mean(acc & (errs <= 20.0))),
                "median_error_m": float(np.median(errs)),
                "inlier_p_at_r020": float(ip_map[0.2]),
                "inlier_p_at_r030": float(ip_map[0.3]),
                "inlier_p_at_r040": float(ip_map[0.4]),
                "inlier_pr_auc": _trapz_auc(ir_c, ip_c),
                "s_p_at_r020": float(sp_map[0.2]),
                "s_pr_auc": _trapz_auc(sr_c, sp_c),
            }
            with open(sp, "w", encoding="utf-8") as fh:
                json.dump(summaries[tag], fh, indent=2)

    payload = {
        "task": "A3",
        "seed": 0,
        "summaries": summaries,
        "comparisons": comparisons,
        "n_traced_windows": len(trace_rows),
    }
    json_path = recon_dir / "cross_script_seed0.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    md_lines = [
        "# Task A3: Cross-Script & Cross-Commit Comparison (`seed=0`)",
        "",
        "## 1. Exact Script Equivalence Verification",
        "",
        "| Pair | Common `j` | Bit/Tol Identical? | Max `|Δerr|` (m) | Max `|Δs|` | Max `|Δinl|` | Acc@20m A | Acc@20m B |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for c in comparisons:
        md_lines.append(
            f"| {c['name']} | {c['n_common_j']} | `{c['identical_all']}` | "
            f"{c['max_abs_diff_error_m']:.3e} | {c['max_abs_diff_s']:.3e} | "
            f"{c['max_abs_diff_n_inliers']} | {c['acc20_a']*100:.2f}% | {c['acc20_b']*100:.2f}% |"
        )
    md_lines.extend(
        [
            "",
            "## 2. 2x2 Factorial Decomposition on `seed=0` (`872` windows)",
            "",
            "| Variant | Commit / GN Init | `kept_ids` | `V_db` | `Acc@20m` | Median err (m) | `n_inliers` P@R=0.20 | PR AUC (`n_inliers`) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    labels = {
        "1a1d522_kept15": ("`1a1d522` (`t = mean(P_db)`)", "`[2..8, 15]` (Traffic-light)"),
        "1a1d522_kept9": ("`1a1d522` (`t = mean(P_db)`)", "`[2..8, 9]` (Traffic-sign)"),
        "bv1_kept15": ("`baseline-v1` (`t = T_init[:3,3]`)", "`[2..8, 15]` (Traffic-light)"),
        "bv1_kept9": ("`baseline-v1` (`t = T_init[:3,3]`)", "`[2..8, 9]` (Traffic-sign)"),
    }
    for tag, (gn_desc, cls_desc) in labels.items():
        s = summaries[tag]
        md_lines.append(
            f"| `{tag}` | {gn_desc} | {cls_desc} | {s['db_vertices']} | "
            f"{s['success_at_20m']*100:.2f}% | {s['median_error_m']:.2f} | "
            f"{s['inlier_p_at_r020']*100:.2f}% | {s['inlier_pr_auc']:.4f} |"
        )
    md_lines.extend(
        [
            "",
            "## 3. First 10 of 25 Traced Differing Windows (`stage_trace_25_windows.csv`)",
            "",
            "| `j` | `q_V` (old->new) | `matches` (old->new) | `inliers` (old->new) | `old_err_m` | `kept15_newgn_err` | `kept9_oldgn_err` | `new_err_m` |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for tr in trace_rows[:10]:
        md_lines.append(
            f"| {tr['j']} | {tr['old_q_V']}->{tr['new_q_V']} | {tr['old_matches']}->{tr['new_matches']} | "
            f"{tr['old_inliers']}->{tr['new_inliers']} | {tr['old_err_m']:.2f} | "
            f"{tr['kept15_newgn_err_m']:.2f} | {tr['kept9_oldgn_err_m']:.2f} | {tr['new_err_m']:.2f} |"
        )
    md_lines.append("")
    md_path = recon_dir / "cross_script_seed0.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved {md_path}, {json_path}, and {trace_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task A3 cross-script and 2x2 seed=0 comparison")
    parser.add_argument("--mode", choices=["run-seed", "analyze"], required=True)
    parser.add_argument("--wt-root", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kept-ids", type=str, default=None, help="Comma-separated override kept_ids")
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--recon-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "run-seed":
        kept = [int(x) for x in args.kept_ids.split(",")] if args.kept_ids else None
        run_seed_mode(
            args.wt_root, args.repo_root, args.seed, kept, args.out_csv, args.out_json
        )
    else:
        analyze_mode(args.repo_root, args.recon_dir)


if __name__ == "__main__":
    main()
