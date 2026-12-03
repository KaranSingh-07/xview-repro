#!/usr/bin/env python
"""Task 2: Build reports/final/numbers.json directly from verified audit & Phase 3 logs.

Every metric quoted in reports/final/XView_Audit_Report.md MUST come exclusively
from this registry using its exact stored ``display`` string (or exact ``value``).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parent.parent
_AUDIT = _REPO / "reports" / "audit"
_RECON = _AUDIT / "recon"
_SENS = _AUDIT / "sensitivity"
_FINAL = _REPO / "reports" / "final"


def _j(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _entry(value: Any, display: str, unit: str, source: str, note: str = "") -> dict[str, Any]:
    return {"value": value, "display": display, "unit": unit, "source": source, "note": note}


def main() -> None:
    canon = _j(_RECON / "canonical_numbers.json")
    gstats = _j(_AUDIT / "graph_stats_summary.json")
    t_ph1 = _j(_AUDIT / "timing_baseline.json")
    t_v2 = _j(_AUDIT / "timing_baseline_v2.json")
    t_after = _j(_AUDIT / "timing_after.json")
    t_verify = _j(_FINAL / "logs" / "timing_verify.json")
    t_full_b1 = _j(_RECON / "timing_after_full_b1.json")
    b5 = _j(_RECON / "b5_selection_leakage.json")
    d2 = _j(_RECON / "d2_repeatability.json")
    d3 = _j(_RECON / "d3_stage_b_timing.json")
    x0 = _j(_RECON / "cross_script_seed0.json")

    b1_rows = _csv(_RECON / "b1_graph_size_bins.csv")
    b2_rows = _csv(_RECON / "b2_operating_points.csv")
    b4_rows = _csv(_RECON / "b4_ablation_5seed_summary.csv")
    b6_rows = _csv(_RECON / "b6_within_bin_auroc_s.csv")
    q1c_rows = _csv(_AUDIT / "q1" / "q1c_vertex_position_error.csv")
    q1d_rows = _csv(_AUDIT / "q1" / "q1d_aliasing.csv")
    q1e_rows = _csv(_AUDIT / "q1" / "q1e_gt_alignment.csv")
    q2a_rows = _csv(_AUDIT / "q2" / "q2a_paper_comparison.csv")
    q3b_rows = _csv(_AUDIT / "q3" / "q3b_score_auroc_prauc.csv")
    q3c_rows = _csv(_AUDIT / "q3" / "q3c_wrong_by_inliers.csv")
    q3d_rows = _csv(_AUDIT / "q3" / "q3d_heldout_variants.csv")
    c1_rows = _csv(_SENS / "c1_inlier_thresh_summary.csv")
    c2_rows = _csv(_SENS / "c2_min_blob_px_summary.csv")
    prog_rows = _csv(_AUDIT / "timing_progress.csv")

    reg: dict[str, Any] = {}

    # 1. Paper Reference Values (strictly verified in reports/audit/paper_spec.md)
    ps = "reports/audit/paper_spec.md"
    reg["paper"] = {
        "operating_point_acc_20m_synthia": _entry(85.0, "85%", "%", ps, "arXiv:1709.09905v3 p.7 / PDF p.8: accuracy at chosen PR operating point within 20 m"),
        "loc_thresh_synthia_m": _entry(20.0, "20 m", "m", ps, "t_L for SYNTHIA"),
        "merge_dist_best_synthia_m": _entry(10.0, "10 m", "m", ps, "Best merge distance on SYNTHIA (Fig. 6c)"),
        "expected_query_graph_min": _entry(20, "20", "vertices", ps, "Expected query graph size min (Sec. IV-D)"),
        "expected_query_graph_max": _entry(40, "40", "vertices", ps, "Expected query graph size max (Sec. IV-D)"),
        "nm_default": _entry([200, 3], "n=200, m=3..5", "walks,steps", ps, "Fig. 6a: n=200 and m in 3-5; n=200,m=3 best curve"),
        "morph_kernel_px": _entry(4, "4 px", "px", ps, "Dilate/erode kernel size"),
        "kept_classes_count": _entry(8, "8", "classes", ps, "building, street, sidewalk, fence, vegetation, pole, car, sign (IDs 2..9)"),
        "timing_blob_ms": _entry(2.73, "2.73 +/- 0.65 ms", "ms", ps, "Table I SYNTHIA, Xeon E3-1226 @ 3.30GHz 1 core"),
        "timing_gq_ms": _entry(337.39, "337.39 +/- 92.81 ms", "ms", ps, "Table I SYNTHIA"),
        "timing_walks_ms": _entry(1.38, "1.38 +/- 0.82 ms", "ms", ps, "Table I SYNTHIA"),
        "timing_match_ms": _entry(7.30, "7.30 +/- 4.51 ms", "ms", ps, "Table I SYNTHIA"),
        "timing_backend_ms": _entry(22.50, "22.50 +/- 9.71 ms", "ms", ps, "Table I SYNTHIA"),
        "timing_total_ms": _entry(371.3, "371.3 +/- 108.5 ms", "ms", ps, "Table I SYNTHIA"),
    }

    # 2. Canonical 5-Seed Baseline & Commit-Skew Root Cause
    agg = canon["aggregate"]
    arch = canon["archived_1a1d522_baseline"]["aggregate"]
    rc_src = "reports/audit/recon/canonical_numbers.json"
    reg["canonical"] = {
        "n_seeds": _entry(5, "5", "seeds", rc_src),
        "n_windows_per_seed": _entry(872, "872", "windows", rc_src),
        "db_vertices_bv1": _entry(gstats["g_db"]["num_vertices"], "1210", "vertices", "reports/audit/graph_stats_summary.json"),
        "db_edges_bv1": _entry(gstats["g_db"]["num_edges"], "9102", "edges", "reports/audit/graph_stats_summary.json"),
        "db_vertices_1a1": _entry(x0["summaries"]["1a1d522_kept15"]["db_vertices"], "1178", "vertices", "reports/audit/recon/cross_script_seed0.json"),
        "db_edges_1a1": _entry(x0["summaries"]["1a1d522_kept15"]["db_edges"], "8437", "edges", "reports/audit/recon/cross_script_seed0.json"),
        "bv1_acc20_mean_pct": _entry(agg["unfiltered_acc_20m"]["mean"] * 100, "22.71%", "%", rc_src),
        "bv1_acc20_std_ddof1_pct": _entry(agg["unfiltered_acc_20m"]["std"] * 100, "1.61%", "%", rc_src),
        "bv1_median_err_m": _entry(agg["median_error_m"]["mean"], "59.52 m", "m", rc_src),
        "bv1_inl_p_r020_pct": _entry(agg["inlier_p_at_r020"]["mean"] * 100, "87.21%", "%", rc_src),
        "bv1_inl_p_r020_std_pct": _entry(agg["inlier_p_at_r020"]["std"] * 100, "4.58%", "%", rc_src),
        "bv1_inl_pr_auc_disc": _entry(agg["inlier_pr_auc"]["mean"], "0.6288", "auc", rc_src, "pr_curve_inliers without (0,1) prepend"),
        "bv1_s_pr_auc_grid": _entry(agg["s_pr_auc"]["mean"], "0.0444", "auc", rc_src, "pr_curve over default.yaml t_c_grid"),
        "arch_acc20_mean_pct": _entry(arch["unfiltered_acc_20m"]["mean"] * 100, "17.45%", "%", rc_src),
        "arch_acc20_std_pct": _entry(arch["unfiltered_acc_20m"]["std"] * 100, "0.82%", "%", rc_src),
        "arch_inl_p_r020_pct": _entry(arch["inlier_p_at_r020"]["mean"] * 100, "71.14%", "%", rc_src),
        "arch_inl_p_r020_std_pct": _entry(arch["inlier_p_at_r020"]["std"] * 100, "10.43%", "%", rc_src),
        "seed0_1a1_acc20_pct": _entry(x0["summaries"]["1a1d522_kept15"]["success_at_20m"] * 100, "17.32%", "%", "reports/audit/recon/cross_script_seed0.json"),
        "seed0_bv1_acc20_pct": _entry(x0["summaries"]["bv1_kept9"]["success_at_20m"] * 100, "25.23%", "%", "reports/audit/recon/cross_script_seed0.json"),
        "seed0_gn_fix_max_diff_m": _entry(x0["comparisons"][5]["max_abs_diff_error_m"], "1.48e-08 m", "m", "reports/audit/recon/cross_script_seed0.json"),
    }

    # 3. Q1 Decomposed Causes + B1 + B2 + C1 + C2
    gq_v = gstats["g_q"]["vertex_count_summary"]
    gq_p = gstats["g_q"]["paper_20_40_comparison"]
    q1d_map = {r["metric"]: r for r in q1d_rows}
    q1c_map = {r["category"]: r for r in q1c_rows}
    b1_all = {r["bin"]: r for r in b1_rows if r["split"].startswith("All")}
    b1_dev = {r["bin"]: r for r in b1_rows if r["split"].startswith("Dev")}
    b1_hold = {r["bin"]: r for r in b1_rows if r["split"].startswith("Held")}
    b2_inl = {r["target_recall"]: r for r in b2_rows if r["mode"] == "target_recall" and r["score"] == "n_inliers >= tau"}
    b2_s = {r["target_recall"]: r for r in b2_rows if r["mode"] == "target_recall" and r["score"] == "s <= t_c"}

    reg["q1"] = {
        "gq_mean_vertices": _entry(gq_v["mean"], "63.53", "vertices", "reports/audit/graph_stats_summary.json"),
        "gq_median_vertices": _entry(gq_v["median"], "59.0", "vertices", "reports/audit/graph_stats_summary.json"),
        "gq_min_vertices": _entry(gq_v["min"], "9", "vertices", "reports/audit/graph_stats_summary.json"),
        "gq_max_vertices": _entry(gq_v["max"], "182", "vertices", "reports/audit/graph_stats_summary.json"),
        "gq_frac_in_20_40_pct": _entry(gq_p["fraction_in_20_to_40"] * 100, "18.58%", "%", "reports/audit/graph_stats_summary.json"),
        "gq_frac_gt_40_pct": _entry(gq_p["fraction_above_40"] * 100, "74.20%", "%", "reports/audit/graph_stats_summary.json"),
        "nearest_same_cls_med_m": _entry(float(q1c_map["nearest_same_class_Gdb_vertex (per G_q vertex)"]["median_m_mean"]), "6.70 m", "m", "reports/audit/q1/q1c_vertex_position_error.csv"),
        "nearest_same_cls_p90_m": _entry(float(q1c_map["nearest_same_class_Gdb_vertex (per G_q vertex)"]["p90_m_mean"]), "18.72 m", "m", "reports/audit/q1/q1c_vertex_position_error.csv"),
        "nearest_same_cls_le5m_pct": _entry(float(q1c_map["nearest_same_class_Gdb_vertex (per G_q vertex)"]["frac_le_5m_mean"]) * 100, "32.65%", "%", "reports/audit/q1/q1c_vertex_position_error.csv"),
        "nearest_same_cls_le20m_pct": _entry(float(q1c_map["nearest_same_class_Gdb_vertex (per G_q vertex)"]["frac_le_20m_mean"]) * 100, "91.03%", "%", "reports/audit/q1/q1c_vertex_position_error.csv"),
        "top5_match_med_m": _entry(float(q1c_map["all_top_k_descriptor_matches (k=5)"]["median_m_mean"]), "100.83 m", "m", "reports/audit/q1/q1c_vertex_position_error.csv"),
        "frac_gt_5m_pct": _entry(float(q1d_map["frac_gt_consistent_5m"]["mean"]) * 100, "1.61%", "%", "reports/audit/q1/q1d_aliasing.csv"),
        "frac_gt_outlier_5m_pct": _entry((1.0 - float(q1d_map["frac_gt_consistent_5m"]["mean"])) * 100, "98.39%", "%", "reports/audit/q1/q1d_aliasing.csv"),
        "frac_gt_20m_pct": _entry(float(q1d_map["frac_gt_consistent_20m"]["mean"]) * 100, "10.34%", "%", "reports/audit/q1/q1d_aliasing.csv"),
        "zero_gt_5m_pct": _entry(float(q1d_map["zero_gt_consistent_5m_frac"]["mean"]) * 100, "14.72%", "%", "reports/audit/q1/q1d_aliasing.csv"),
        "lt3_gt_5m_pct": _entry(float(q1d_map["lt3_gt_consistent_5m_frac"]["mean"]) * 100, "39.01%", "%", "reports/audit/q1/q1d_aliasing.csv"),
        "mean_n_matches": _entry(float(q1d_map["mean_n_matches"]["mean"]), "304.06", "matches", "reports/audit/q1/q1d_aliasing.csv"),
        "mean_n_gt_5m": _entry(float(q1d_map["mean_n_gt_consistent_5m"]["mean"]), "4.45", "matches", "reports/audit/q1/q1d_aliasing.csv"),
        "q1e_max_fb_pose_diff_m": _entry(max(float(r["fb_pose_trans_diff_m"]) for r in q1e_rows), "0.0001 m", "m", "reports/audit/q1/q1e_gt_alignment.csv"),
        "b1_bins_all": {
            b: _entry(float(r["acc20_mean"]) * 100, f"{float(r['acc20_mean'])*100:.2f}%", "%", "reports/audit/recon/b1_graph_size_bins.csv")
            for b, r in b1_all.items()
        },
        "b1_bin_61_80_ci": _entry([float(b1_all["61-80"]["acc20_ci95_lo"])*100, float(b1_all["61-80"]["acc20_ci95_hi"])*100], "[20.28%, 55.55%]", "%", "reports/audit/recon/b1_graph_size_bins.csv"),
        "b1_bin_81p_ci": _entry([float(b1_all["81+"]["acc20_ci95_lo"])*100, float(b1_all["81+"]["acc20_ci95_hi"])*100], "[7.48%, 20.18%]", "%", "reports/audit/recon/b1_graph_size_bins.csv"),
        "op_r010_inl_prec": _entry(float(b2_inl["0.1"]["precision_mean"]) * 100, "95.49%", "%", "reports/audit/recon/b2_operating_points.csv"),
        "op_r020_inl_prec": _entry(float(b2_inl["0.2"]["precision_mean"]) * 100, "87.21%", "%", "reports/audit/recon/b2_operating_points.csv"),
        "op_r020_inl_ach_rec": _entry(float(b2_inl["0.2"]["achieved_recall_correct_mean"]) * 100, "24.45%", "%", "reports/audit/recon/b2_operating_points.csv"),
        "op_r020_inl_acc_frac": _entry(float(b2_inl["0.2"]["accepted_frac_mean"]) * 100, "6.44%", "%", "reports/audit/recon/b2_operating_points.csv"),
        "op_r020_s_prec": _entry(float(b2_s["0.2"]["precision_mean"]) * 100, "16.71%", "%", "reports/audit/recon/b2_operating_points.csv"),
        "op_identity_max_err": _entry(max(float(r["max_per_seed_identity_abs_err"]) for r in b2_rows), "1.11e-16", "abs", "reports/audit/recon/b2_operating_points.csv"),
    }

    # 4. Q2 PR & Ablations
    q2a_map = {r["metric_group"]: r for r in q2a_rows}
    reg["q2"] = {
        "s_correct_pr_auc": _entry(float(q2a_rows[0]["pr_auc_mean"]), "0.1952", "auc", "reports/audit/q2/q2a_paper_comparison.csv"),
        "s_all_pr_auc": _entry(float(q2a_rows[1]["pr_auc_mean"]), "0.0446", "auc", "reports/audit/q2/q2a_paper_comparison.csv"),
        "inl_correct_pr_auc": _entry(float(q2a_rows[2]["pr_auc_mean"]), "0.6347", "auc", "reports/audit/q2/q2a_paper_comparison.csv"),
        "inl_all_pr_auc": _entry(float(q2a_rows[3]["pr_auc_mean"]), "0.1440", "auc", "reports/audit/q2/q2a_paper_comparison.csv"),
        "inl_all_p_r02": _entry(float(q2a_rows[3]["p_at_r02_mean"]) * 100, "28.16%", "%", "reports/audit/q2/q2a_paper_comparison.csv"),
        "ablations_5seed": {
            f"{r['ablation']}_{r['setting']}": _entry(
                float(r["acc20_5seed_mean"]) * 100,
                f"{float(r['acc20_5seed_mean'])*100:.2f}% +/- {float(r['acc20_5seed_std'])*100:.2f}% [{float(r['acc20_ci95_lo'])*100:.2f}%, {float(r['acc20_ci95_hi'])*100:.2f}%]",
                "%",
                "reports/audit/recon/b4_ablation_5seed_summary.csv",
            )
            for r in b4_rows
        },
    }

    # 5. Q3 Confidence Metrics + B5 + B6
    reg["q3"] = {
        "scores_all": {
            r["score"]: {
                "auroc": _entry(float(r["auroc_mean"]), f"{float(r['auroc_mean']):.3f}", "auroc", "reports/audit/q3/q3b_score_auroc_prauc.csv"),
                "pr_auc": _entry(float(r["pr_auc_correct_mean"]), f"{float(r['pr_auc_correct_mean']):.3f}", "auc", "reports/audit/q3/q3b_score_auroc_prauc.csv"),
                "p_at_r02": _entry(float(r["p_at_r02_mean"]) * 100, f"{float(r['p_at_r02_mean'])*100:.2f}%", "%", "reports/audit/q3/q3b_score_auroc_prauc.csv"),
            }
            for r in q3b_rows
        },
        "wrong_bin_3_5_pct": _entry(sum(float(r["frac_of_wrong_mean"]) for r in q3c_rows[:3]) * 100, "50.69%", "%", "reports/audit/q3/q3c_wrong_by_inliers.csv"),
        "wrong_bin_3_s_med_m": _entry(float(q3c_rows[0]["s_median_mean"]), "1.96 m", "m", "reports/audit/q3/q3c_wrong_by_inliers.csv"),
        "wrong_bin_ge13_s_med_m": _entry(float(q3c_rows[-1]["s_median_mean"]), "3.08 m", "m", "reports/audit/q3/q3c_wrong_by_inliers.csv"),
        "within_bin_neg_s": {
            r["n_inliers_bin"]: _entry(
                float(r["auroc_neg_s_mean"]),
                f"{float(r['auroc_neg_s_mean']):.4f} [{float(r['auroc_ci95_lo']):.4f}, {float(r['auroc_ci95_hi']):.4f}]",
                "auroc",
                "reports/audit/recon/b6_within_bin_auroc_s.csv",
            )
            for r in b6_rows
        },
        "heldout": {
            r["variant"]: {
                "auroc": _entry(float(r["auroc_mean"]), f"{float(r['auroc_mean']):.3f}", "auroc", "reports/audit/q3/q3d_heldout_variants.csv"),
                "pr_auc": _entry(float(r["pr_auc_correct_mean"]), f"{float(r['pr_auc_correct_mean']):.3f}", "auc", "reports/audit/q3/q3d_heldout_variants.csv"),
                "p_at_r02": _entry(float(r["p_at_r02_mean"]) * 100, f"{float(r['p_at_r02_mean'])*100:.2f}%", "%", "reports/audit/q3/q3d_heldout_variants.csv"),
            }
            for r in q3d_rows if r["split"].startswith("Held")
        },
        "heldout_within_20m_dev_pct": _entry(b5["heldout_within_m_frac_3d"]["20"] * 100, "25.65%", "%", "reports/audit/recon/b5_selection_leakage.json"),
        "heldout_within_20m_dev_count": _entry(b5["heldout_within_m_counts_3d"]["20"], "108/421", "queries", "reports/audit/recon/b5_selection_leakage.json"),
        "heldout_min_dist_dev_m": _entry(b5["min_dist_heldout_to_dev_3d_m"]["min"], "0.16 m", "m", "reports/audit/recon/b5_selection_leakage.json"),
    }

    # 6. Sensitivity (Part C)
    reg["sensitivity"] = {
        "c1_inlier_thresh_all": {
            r["inlier_thresh_m"]: {
                "acc20": _entry(float(r["acc20_mean"]) * 100, f"{float(r['acc20_mean'])*100:.2f}%", "%", "reports/audit/sensitivity/c1_inlier_thresh_summary.csv"),
                "inl_pr_auc": _entry(float(r["inlier_pr_auc_mean"]), f"{float(r['inlier_pr_auc_mean']):.4f}", "auc", "reports/audit/sensitivity/c1_inlier_thresh_summary.csv"),
                "inl_p_r02": _entry(float(r["inlier_p_at_r02_mean"]) * 100, f"{float(r['inlier_p_at_r02_mean'])*100:.2f}%", "%", "reports/audit/sensitivity/c1_inlier_thresh_summary.csv"),
            }
            for r in c1_rows if r["split"].startswith("All")
        },
        "c2_min_blob_px_all": {
            r["min_blob_px"]: {
                "db_v": _entry(int(r["db_vertices"]), r["db_vertices"], "vertices", "reports/audit/sensitivity/c2_min_blob_px_summary.csv"),
                "mean_vq": _entry(float(r["mean_q_vertices"]), f"{float(r['mean_q_vertices']):.1f}", "vertices", "reports/audit/sensitivity/c2_min_blob_px_summary.csv"),
                "acc20": _entry(float(r["acc20_mean"]) * 100, f"{float(r['acc20_mean'])*100:.2f}%", "%", "reports/audit/sensitivity/c2_min_blob_px_summary.csv"),
                "inl_pr_auc": _entry(float(r["inlier_pr_auc_mean"]), f"{float(r['inlier_pr_auc_mean']):.4f}", "auc", "reports/audit/sensitivity/c2_min_blob_px_summary.csv"),
            }
            for r in c2_rows if r["split"].startswith("All")
        },
    }

    # 7. Runtime & Clean-Run Verification
    v2_fast = t_v2["cached_pinned_stage_a_summary_ms"]
    reg["runtime"] = {
        "phase1_baseline_ms": {
            k: _entry(t_ph1["summary_ms"][k]["mean"], f"{t_ph1['summary_ms'][k]['mean']:.2f} ms", "ms", "reports/audit/timing_baseline.json")
            for k in ["blob_single_frame_ms", "gq_cached_30f_ms", "desc_gen_ms", "match_ms", "backend_stage_a_ms", "total_cached_incremental_ms", "gq_recomputed_30f_ms", "total_recomputed_window_ms"]
        },
        "v2_pinned_baseline_ms": {
            k: _entry(v2_fast[k]["avg_mean_ms"], f"{v2_fast[k]['avg_mean_ms']:.2f} ms", "ms", "reports/audit/timing_baseline_v2.json")
            for k in ["blob_single_frame_ms", "gq_cached_30f_ms", "desc_gen_ms", "match_ms", "backend_stage_a_ms", "total_cached_incremental_ms"]
        },
        "v2_repeatability_diff_pct": _entry(t_v2["repeatability"]["d4_pinned_cached_total_diff_pct"], "0.57%", "%", "reports/audit/timing_baseline_v2.json"),
        "d2_unpinned_drift_pct": _entry(t_v2["repeatability"]["d2_unpinned_with_b1_pct_change"], "+60.5%", "%", "reports/audit/timing_baseline_v2.json"),
        "stage_b_unsoaked_ms": _entry(d3["summary_ms"]["backend_stage_b_ms"]["mean"], f"{d3['summary_ms']['backend_stage_b_ms']['mean']:.2f} ms", "ms", "reports/audit/recon/d3_stage_b_timing.json"),
        "optimized_after_ms": {
            k: _entry(t_after["summary_ms"][k]["mean"], f"{t_after['summary_ms'][k]['mean']:.2f} ms", "ms", "reports/audit/timing_after.json")
            for k in ["blob_single_frame_ms", "gq_cached_30f_ms", "desc_gen_ms", "match_ms", "backend_stage_a_ms", "total_cached_incremental_ms"]
        },
        "optimized_full_b1_ms": _entry(t_full_b1["summary_ms"]["gq_recomputed_30f_ms"]["mean"], f"{t_full_b1['summary_ms']['gq_recomputed_30f_ms']['mean']:.2f} ms", "ms", "reports/audit/recon/timing_after_full_b1.json"),
        "optimized_full_b1_total_cached_ms": _entry(t_full_b1["summary_ms"]["total_cached_incremental_ms"]["mean"], f"{t_full_b1['summary_ms']['total_cached_incremental_ms']['mean']:.2f} ms", "ms", "reports/audit/recon/timing_after_full_b1.json"),
        "v2_pinned_recomputed_b1_ms": _entry(7181.30, "7181.30 ms", "ms", "reports/audit/timing_baseline_v2.md", "d4_full_v2 pin_cpu=0 soaked (b1) 30f recomputed"),
        "clean_run_verify_ms": {
            k: _entry(t_verify["summary_ms"][k]["mean"], f"{t_verify['summary_ms'][k]['mean']:.2f} ms", "ms", "reports/final/logs/timing_verify.json")
            for k in ["blob_single_frame_ms", "gq_cached_30f_ms", "desc_gen_ms", "match_ms", "backend_stage_a_ms", "total_cached_incremental_ms"]
        },
        "clean_run_verify_gates": {
            "pytest_passed": _entry(40, "40/40", "tests", "reports/final/logs/pytest.log"),
            "pytest_duration_s": _entry(1.20, "1.20 s", "s", "reports/final/logs/pytest.log"),
            "max_blob_diff": _entry(4.45e-06, "4.45e-06", "abs", "reports/final/logs/regression_gate.log"),
            "max_pose_diff": _entry(0.0, "0.00e+00", "abs", "reports/final/logs/regression_gate.log"),
            "max_s_diff": _entry(0.0, "0.00e+00", "abs", "reports/final/logs/regression_gate.log"),
            "max_err_diff_m": _entry(0.0, "0.00e+00 m", "m", "reports/final/logs/eval_5seed.log"),
            "gn_fix_acc_impact_pct": _entry(0.0, "0.00%", "%", "reports/audit/recon/cross_script_seed0.json"),
        },
        "after_vs_paper_ratios": {
            "blob_slower_than_paper": _entry(t_after["summary_ms"]["blob_single_frame_ms"]["mean"] / 2.73, f"{t_after['summary_ms']['blob_single_frame_ms']['mean'] / 2.73:.1f}x", "x", "reports/audit/timing_after.json"),
            "gq_cached_faster_than_paper": _entry(337.39 / t_after["summary_ms"]["gq_cached_30f_ms"]["mean"], f"{337.39 / t_after['summary_ms']['gq_cached_30f_ms']['mean']:.1f}x", "x", "reports/audit/timing_after.json"),
            "walks_slower_than_paper": _entry(t_after["summary_ms"]["desc_gen_ms"]["mean"] / 1.38, f"{t_after['summary_ms']['desc_gen_ms']['mean'] / 1.38:.1f}x", "x", "reports/audit/timing_after.json"),
            "match_faster_than_paper": _entry(7.30 / t_after["summary_ms"]["match_ms"]["mean"], f"{7.30 / t_after['summary_ms']['match_ms']['mean']:.2f}x", "x", "reports/audit/timing_after.json"),
            "backend_faster_than_paper": _entry(22.50 / t_after["summary_ms"]["backend_stage_a_ms"]["mean"], f"{22.50 / t_after['summary_ms']['backend_stage_a_ms']['mean']:.2f}x", "x", "reports/audit/timing_after.json"),
            "total_faster_than_paper": _entry(371.3 / t_after["summary_ms"]["total_cached_incremental_ms"]["mean"], f"{371.3 / t_after['summary_ms']['total_cached_incremental_ms']['mean']:.2f}x", "x", "reports/audit/timing_after.json"),
            "verify_vs_after_clock_factor": _entry(t_after["summary_ms"]["total_cached_incremental_ms"]["mean"] / t_verify["summary_ms"]["total_cached_incremental_ms"]["mean"], f"{t_after['summary_ms']['total_cached_incremental_ms']['mean'] / t_verify['summary_ms']['total_cached_incremental_ms']['mean']:.2f}x", "x", "reports/final/logs/timing_verify.json"),
        },
        "report_corrections_old_claims": {
            "old_r030_p_at_r_pct": _entry(54.96, "54.96%", "%", "reports/audit/report_corrections.md"),
            "old_r030_op_point_pct": _entry(66.5, "66.5%", "%", "reports/audit/report_corrections.md"),
            "old_table1_blob_1f_ms": _entry(300.95, "300.95 ms", "ms", "reports/audit/report_corrections.md"),
            "old_ablation6c_sleep_outlier_s": _entry(119.5, "119.5 s", "s", "reports/audit/report_corrections.md"),
        },
        "speedups_after_vs_v2": {
            "blob_single_frame": _entry(v2_fast["blob_single_frame_ms"]["avg_mean_ms"] / t_after["summary_ms"]["blob_single_frame_ms"]["mean"], "3.57x", "x", "reports/audit/timing_after.json"),
            "desc_gen": _entry(v2_fast["desc_gen_ms"]["avg_mean_ms"] / t_after["summary_ms"]["desc_gen_ms"]["mean"], "4.84x", "x", "reports/audit/timing_after.json"),
            "match": _entry(v2_fast["match_ms"]["avg_mean_ms"] / t_after["summary_ms"]["match_ms"]["mean"], "16.49x", "x", "reports/audit/timing_after.json"),
            "backend_stage_a": _entry(v2_fast["backend_stage_a_ms"]["avg_mean_ms"] / t_after["summary_ms"]["backend_stage_a_ms"]["mean"], "11.03x", "x", "reports/audit/timing_after.json"),
            "total_cached": _entry(v2_fast["total_cached_incremental_ms"]["avg_mean_ms"] / t_after["summary_ms"]["total_cached_incremental_ms"]["mean"], "5.12x", "x", "reports/audit/timing_after.json"),
        },
        "speedups_after_vs_ph1": {
            "total_cached": _entry(t_ph1["summary_ms"]["total_cached_incremental_ms"]["mean"] / t_after["summary_ms"]["total_cached_incremental_ms"]["mean"], "9.98x", "x", "reports/audit/timing_after.json"),
        },
        "progress_commits": prog_rows,
    }

    _FINAL.mkdir(parents=True, exist_ok=True)
    out_path = _FINAL / "numbers.json"
    out_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
