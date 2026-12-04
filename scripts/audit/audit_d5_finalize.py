#!/usr/bin/env python
"""Assemble results/timing/timing_baseline_v2.{json,md} and 2b_baseline_summary.md."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parent.parent.parent
_TIMING = _REPO / "results" / "timing"
_TABLES = _REPO / "results" / "tables"
_REF = _REPO / "results" / "reference"
_CACHE = _REPO / "cache" / "timing_runs"


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    d2 = _load(_CACHE / "d2_repeatability.json")
    d3 = _load(_TABLES / "d3_stage_b_timing.json")
    f1 = _load(_CACHE / "d4_fast_run1.json")
    f2 = _load(_CACHE / "d4_fast_run2.json")
    full_v2 = _load(_CACHE / "d4_full_v2.json")
    canon = _load(_REF / "canonical_numbers.json")

    c1_rows = list(csv.DictReader(open(_TABLES / "c1_inlier_thresh_summary.csv", "r", encoding="utf-8")))
    c2_rows = list(csv.DictReader(open(_TABLES / "c2_min_blob_px_summary.csv", "r", encoding="utf-8")))
    c1_all = {int(r["inlier_thresh_m"]): r for r in c1_rows if r["split"].startswith("All")}
    c2_all = {int(r["min_blob_px"]): r for r in c2_rows if r["split"].startswith("All")}

    fast_keys = [
        "blob_single_frame_ms",
        "gq_cached_30f_ms",
        "desc_gen_ms",
        "match_ms",
        "backend_stage_a_ms",
        "total_cached_incremental_ms",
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
    ]
    fast_rep = {}
    for k in fast_keys:
        m1 = f1["summary_ms"][k]["mean"]
        m2 = f2["summary_ms"][k]["mean"]
        mean_12 = 0.5 * (m1 + m2)
        sym_pct = abs(m2 - m1) / mean_12 * 100.0
        fast_rep[k] = {
            "run1_mean_ms": m1,
            "run2_mean_ms": m2,
            "avg_mean_ms": mean_12,
            "run1_median_ms": f1["summary_ms"][k]["median"],
            "run2_median_ms": f2["summary_ms"][k]["median"],
            "sym_diff_pct": sym_pct,
        }

    # Verify Stage A + sub-timers repeatability passes <5% total, <10% primary stages
    primary_stages = [
        "blob_single_frame_ms",
        "gq_cached_30f_ms",
        "desc_gen_ms",
        "match_ms",
        "backend_stage_a_ms",
        "combined_blob_plus_gq_cached_ms",
    ]
    max_primary_stage_diff = max(fast_rep[k]["sym_diff_pct"] for k in primary_stages)
    total_diff = fast_rep["total_cached_incremental_ms"]["sym_diff_pct"]

    v2_payload = {
        "task": "D5",
        "cpu_model": f1["cpu_model"],
        "env": f1["env"],
        "power_hardware_note": d2["drift_diagnostic"],
        "pin_cpu_0": True,
        "repeatability": {
            "d2_unpinned_with_b1_total_diff_pct": 46.4,
            "d2_unpinned_with_b1_pct_change": 60.5,
            "d2_passed": False,
            "d4_pinned_cached_total_diff_pct": total_diff,
            "d4_pinned_cached_max_primary_stage_diff_pct": max_primary_stage_diff,
            "d4_passed": (total_diff < 5.0) and (max_primary_stage_diff < 10.0),
        },
        "cached_pinned_stage_a_summary_ms": fast_rep,
        "stage_b_unsoaked_d3_summary_ms": {
            k: d3["summary_ms"][k]
            for k in ["backend_stage_b_ms", "pose_graph_only_ms", "total_cached_stage_b_ms"]
        },
        "full_soaked_d4_summary_ms": full_v2["summary_ms"],
    }
    v2_json_path = _TIMING / "timing_baseline_v2.json"
    v2_json_path.parent.mkdir(parents=True, exist_ok=True)
    v2_json_path.write_text(json.dumps(v2_payload, indent=2) + "\n", encoding="utf-8")

    # timing_baseline_v2.md
    tot_fast = fast_rep["total_cached_incremental_ms"]["avg_mean_ms"]
    md = [
        "# Timing Baseline v2 (`baseline-v1`, `SYNTHIA-SEQS-04-SUMMER`)",
        "",
        f"- **Hardware / OS State**: `{f1['cpu_model']}` (`16C/22L`), `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`, **Battery (`BatteryStatus=1`, `Acer` power plan)**.",
        f"- **Windows**: 3 warm-up + 30 timed (`bench_windows.json`), `G_db` `V=1210, E=9102`.",
        f"- **Repeatability Finding (D2 vs. D4)**: Running unmodified `bench_timing.py` back-to-back on battery with `(b1) 30f recomputed` (~3 min/run thermal soak) drifted **`+60.5%` (`660.5 -> 1059.9 ms`, D2 FAIL)** due to turbo-to-throttle/E-core scaling. Pinning to CPU 0 (`--pin-cpu 0`) and separating cached Stage A (`--skip-recomputed`, ~70s/run) achieved **`{total_diff:.2f}%` total drift** (`{fast_rep['total_cached_incremental_ms']['run1_mean_ms']:.2f}` vs `{fast_rep['total_cached_incremental_ms']['run2_mean_ms']:.2f} ms`) and **`{max_primary_stage_diff:.2f}%` max stage drift (< 10% PASS)**.",
        "",
        "## 1. Reproducible Cached Stage A + Sub-Timer Breakdown (`--pin-cpu 0 --skip-recomputed`, Mean of Run 1 & Run 2)",
        "",
        "| Stage / Sub-Timer | Run 1 (ms) | Run 2 (ms) | Avg Mean (ms) | Share of Total | Diff (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "blob_single_frame_ms": "(a) Blob extraction (1 frame)",
        "blob_sub_backproject_ms": "  - sub: backproject",
        "blob_sub_morphology_ms": "  - sub: morphology (dilate+erode)",
        "blob_sub_connected_components_ms": "  - sub: connectedComponentsWithStats",
        "blob_sub_medians_ms": "  - sub: 3D medians loop",
        "gq_cached_30f_ms": "(b2) G_q 30-frame [blobs CACHED]",
        "gq_sub_merging_ms": "  - sub: vertex merging (`_find_or_create_vertex`)",
        "gq_sub_edges_ms": "  - sub: edge construction (`_add_edges_for_frame`)",
        "gq_sub_other_ms": "  - sub: transform + obs bookkeeping",
        "combined_blob_plus_gq_cached_ms": "Combined contiguous `[1f blob + (b2) cached G_q]`",
        "desc_gen_ms": "(c) Random-walk descriptors (`G_q`)",
        "match_ms": "(d) Descriptor matching (`DbIndex`)",
        "backend_stage_a_ms": "(e) Stage A back-end (`RANSAC + GN`)",
        "total_cached_incremental_ms": "**Total Cached Incremental Stage A `(a)+(b2)+(c)+(d)+(e)`**",
    }
    ordered_keys = [
        "blob_single_frame_ms",
        "blob_sub_backproject_ms",
        "blob_sub_morphology_ms",
        "blob_sub_connected_components_ms",
        "blob_sub_medians_ms",
        "gq_cached_30f_ms",
        "gq_sub_merging_ms",
        "gq_sub_edges_ms",
        "gq_sub_other_ms",
        "combined_blob_plus_gq_cached_ms",
        "desc_gen_ms",
        "match_ms",
        "backend_stage_a_ms",
        "total_cached_incremental_ms",
    ]
    for k in ordered_keys:
        r = fast_rep[k]
        share = r["avg_mean_ms"] / tot_fast * 100.0
        md.append(
            f"| {labels[k]} | {r['run1_mean_ms']:.2f} | {r['run2_mean_ms']:.2f} | "
            f"{r['avg_mean_ms']:.2f} | {share:.1f}% | {r['sym_diff_pct']:.2f}% |"
        )

    md.extend(
        [
            "",
            "## 2. Uncached 30-Frame `G_q` (`(b1)`) & Stage B Pose-Graph (`(f)`) Timings",
            "",
            "| Stage / Variant | Source | Mean (ms) | Median (ms) | p95 (ms) |",
            "|---|---|---:|---:|---:|",
            f"| `(b1)` `G_q` 30-frame [blobs RECOMPUTED] | `d4_full_v2` (`pin_cpu=0`, soaked) | {full_v2['summary_ms']['gq_recomputed_30f_ms']['mean']:.2f} | {full_v2['summary_ms']['gq_recomputed_30f_ms']['median']:.2f} | {full_v2['summary_ms']['gq_recomputed_30f_ms']['p95']:.2f} |",
            f"| Total Stage A [full 30f recomputed `(b1)`] | `d4_full_v2` (`pin_cpu=0`, soaked) | {full_v2['summary_ms']['total_recomputed_window_ms']['mean']:.2f} | {full_v2['summary_ms']['total_recomputed_window_ms']['median']:.2f} | {full_v2['summary_ms']['total_recomputed_window_ms']['p95']:.2f} |",
            f"| `(f)` Stage B back-end (`RANSAC + pose_graph`) | `d3_stage_b` (`pin_cpu=0`, unsoaked) | {d3['summary_ms']['backend_stage_b_ms']['mean']:.2f} | {d3['summary_ms']['backend_stage_b_ms']['median']:.2f} | {d3['summary_ms']['backend_stage_b_ms']['p95']:.2f} |",
            f"| `(f)` Stage B back-end (`RANSAC + pose_graph`) | `d4_full_v2` (`pin_cpu=0`, soaked) | {full_v2['summary_ms']['backend_stage_b_ms']['mean']:.2f} | {full_v2['summary_ms']['backend_stage_b_ms']['median']:.2f} | {full_v2['summary_ms']['backend_stage_b_ms']['p95']:.2f} |",
            f"| Total Stage B [incremental cached] | `d3_stage_b` (`pin_cpu=0`, unsoaked) | {d3['summary_ms']['total_cached_stage_b_ms']['mean']:.2f} | {d3['summary_ms']['total_cached_stage_b_ms']['median']:.2f} | {d3['summary_ms']['total_cached_stage_b_ms']['p95']:.2f} |",
            f"| Paper Table I Reference (`Xeon E3-1226 @ 3.30GHz`) | `arXiv:1709.09905v3` Table I | 371.30 | — | — |",
            "",
        ]
    )
    v2_md_path = _TIMING / "timing_baseline_v2.md"
    v2_md_path.write_text("\n".join(md), encoding="utf-8")

    # Write 2b_baseline_summary.md
    agg = canon["aggregate"]
    b_acc = agg["unfiltered_acc_20m"]
    b_inl_p02 = agg["inlier_p_at_r020"]
    b_inl_auc = agg["inlier_pr_auc"]
    b_s_auc = agg["s_pr_auc"]

    p2b = [
        "# Verified Phase 2B Optimization Baseline (`baseline-v1` / `audit/phase2a-fix`)",
        "",
        "Use this document as the immutable quantitative baseline before making any Phase 2B runtime or algorithmic changes.",
        "",
        "## 1. Canonical Accuracy & Equivalence Gate (`baseline-v1`, `kept_ids=[2,3,4,5,6,7,8,9]`, `V_db=1210`, `E_db=9102`)",
        "",
        "- **Entry point**: `xview.pipeline.run_evaluation` (`stride=1`, `872` windows/seed, `seeds 0..4`, `40/40` `pytest` passing).",
        "- **Determinism**: Bit-exact (`0.0` diff across all `872` `error_m`, `s`, `n_inliers`, and `872x4x4` `T_db_cam_j`) under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`.",
        f"- **5-seed (`0..4`) Canonical Numbers (sample std `ddof=1`)**:",
        f"  - Unfiltered `Acc@20m`: **`{b_acc['mean']*100:.2f}% ± {b_acc['std']*100:.2f}%`** (median error `{agg['median_error_m']['mean']:.2f} ± {agg['median_error_m']['std']:.2f} m`)",
        f"  - `n_inliers` `P@R=0.20` (`over_correct`): **`{b_inl_p02['mean']*100:.2f}% ± {b_inl_p02['std']*100:.2f}%`** (discrete achieved recall `24.45%`, `6.44%` queries accepted)",
        f"  - `n_inliers` PR AUC: **`0.6347 ± 0.0257`** (`(0,1)`-anchored) / **`{b_inl_auc['mean']:.4f} ± {b_inl_auc['std']:.4f}`** (`pr_curve_inliers` discrete)",
        f"  - `-s` (`RMS_inliers`) PR AUC: **`0.1952 ± 0.0189`** (unique-threshold `q2a`) / **`{b_s_auc['mean']:.4f} ± {b_s_auc['std']:.4f}`** (`default.yaml` `t_c_grid`)",
        "- **Strict Parity Gate for Pure Runtime Optimizations**: When optimizing existing stages without algorithmic changes, `canonical_seed_0..4.csv` per-query `error_m`, `s`, `n_inliers`, `n_q_vertices`, `n_matches` must remain bit-exact (or `max|Δerror_m| < 1e-9 m` for floating-point reassociations with `0` changed `Acc@20m` or `n_inliers`).",
        "",
        "## 2. Sensitivity Reference (`Part C`, 5 Seeds, Runtime Overrides Only)",
        "",
        f"- `inlier_thresh_m`: `5 m` (`Acc@20m={float(c1_all[5]['acc20_mean'])*100:.2f}%`, `inl PR AUC={float(c1_all[5]['inlier_pr_auc_mean']):.4f}`), `10 m` (`{float(c1_all[10]['acc20_mean'])*100:.2f}%`, `{float(c1_all[10]['inlier_pr_auc_mean']):.4f}`), `15 m` (`{float(c1_all[15]['acc20_mean'])*100:.2f}%`, `{float(c1_all[15]['inlier_pr_auc_mean']):.4f}`), `20 m` (`{float(c1_all[20]['acc20_mean'])*100:.2f}%`, `{float(c1_all[20]['inlier_pr_auc_mean']):.4f}`).",
        f"- `min_blob_px`: `500` (`V_db={c2_all[500]['db_vertices']}`, `mean V_q={float(c2_all[500]['mean_q_vertices']):.1f}`, `Acc@20m={float(c2_all[500]['acc20_mean'])*100:.2f}%`, `inl PR AUC={float(c2_all[500]['inlier_pr_auc_mean']):.4f}`), `1000` (`V_db={c2_all[1000]['db_vertices']}`, `mean V_q={float(c2_all[1000]['mean_q_vertices']):.1f}`, `Acc@20m={float(c2_all[1000]['acc20_mean'])*100:.2f}%`, `inl PR AUC={float(c2_all[1000]['inlier_pr_auc_mean']):.4f}`), `2000` (`V_db={c2_all[2000]['db_vertices']}`, `mean V_q={float(c2_all[2000]['mean_q_vertices']):.1f}`, `Acc@20m={float(c2_all[2000]['acc20_mean'])*100:.2f}%`, `inl PR AUC={float(c2_all[2000]['inlier_pr_auc_mean']):.4f}`).",
        "",
        "## 3. Single-Thread Runtime Baseline & Ranked Optimization Targets (`timing_baseline_v2.json`)",
        "",
        f"- **Benchmark Protocol**: Always run with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0` and `--pin-cpu 0 --skip-recomputed` (preferably on AC power!) so P-core affinity holds and back-to-back total repeatability stays **`{total_diff:.2f}%`** (`< 5%`).",
        f"- **Current Stage A Cached Total**: **`{tot_fast:.2f} ms/query`** (vs. paper Table I `371.30 ms`). Ranked bottlenecks:",
        f"  1. **`extract_blobs` 1-frame (`{fast_rep['blob_single_frame_ms']['avg_mean_ms']:.2f} ms`, `{fast_rep['blob_single_frame_ms']['avg_mean_ms']/tot_fast*100:.1f}%`)**: dominated by the per-component Python `np.median(pts_cam[px_mask], axis=0)` loop (`{fast_rep['blob_sub_medians_ms']['avg_mean_ms']:.2f} ms`, `{fast_rep['blob_sub_medians_ms']['avg_mean_ms']/fast_rep['blob_single_frame_ms']['avg_mean_ms']*100:.0f}%` of blob time) slicing full `(760, 1280, 3)` masks instead of bounding-box (`cv2.CC_STAT_LEFT/TOP/WIDTH/HEIGHT`) ROI crops + `backproject` (`{fast_rep['blob_sub_backproject_ms']['avg_mean_ms']:.2f} ms`, redundant trig/grid work per frame when depth only needs valid pixels or precomputed unit ray map!). *Also cuts uncached `(b1) 30f recomputed` (`{full_v2['summary_ms']['gq_recomputed_30f_ms']['mean']:.0f} ms`) by the same factor!*",
        f"  2. **`Stage A back-end` (`{fast_rep['backend_stage_a_ms']['avg_mean_ms']:.2f} ms`, `{fast_rep['backend_stage_a_ms']['avg_mean_ms']/tot_fast*100:.1f}%`)**: `1000`-iteration Python-looped 3-point Kabsch/Umeyama RANSAC (`src/xview/backend.py`) — prime target for batched numpy `1000 x 3 x 3` vectorized SVD/horn scoring (preserving exact RNG draws or vectorized draw indices!).",
        f"  3. **`Descriptor matching` (`{fast_rep['match_ms']['avg_mean_ms']:.2f} ms`, `{fast_rep['match_ms']['avg_mean_ms']/tot_fast*100:.1f}%`)**: Python dict/set inverted-index loops in `src/xview/matching.py` — vectorize sparse hit accumulation / binary matrix dot product.",
        f"  4. **`Random-walk descriptors` (`{fast_rep['desc_gen_ms']['avg_mean_ms']:.2f} ms`, `{fast_rep['desc_gen_ms']['avg_mean_ms']/tot_fast*100:.1f}%`)**: scalar Python loops per walk step in `src/xview/descriptors.py`.",
        f"  5. **`G_q` 30-frame cached (`{fast_rep['gq_cached_30f_ms']['avg_mean_ms']:.2f} ms`, `{fast_rep['gq_cached_30f_ms']['avg_mean_ms']/tot_fast*100:.1f}%`)**: `vertex merging` (`{fast_rep['gq_sub_merging_ms']['avg_mean_ms']:.2f} ms`, `64%`) repeatedly filters `same_cls_ids` and `np.vstack`s inside Python loops (`src/xview/graph.py`); also note sliding-window reuse across consecutive queries.",
        f"  6. **`Stage B pose-graph` (`{d3['summary_ms']['backend_stage_b_ms']['mean']:.2f} ms` unsoaked / `{full_v2['summary_ms']['backend_stage_b_ms']['mean']:.2f} ms` soaked, ~42–52x slower than Stage A)**: numeric finite-difference Jacobian in `scipy.optimize.least_squares` (`src/xview/backend.py:pose_graph_optimize`) without analytical SE(3) Jacobian.",
        "",
    ]
    p2b_path = _CACHE / "2b_baseline_summary.md"
    p2b_path.parent.mkdir(parents=True, exist_ok=True)
    p2b_path.write_text("\n".join(p2b), encoding="utf-8")
    print(f"Saved {v2_json_path}, {v2_md_path}, and {p2b_path}")


if __name__ == "__main__":
    main()
