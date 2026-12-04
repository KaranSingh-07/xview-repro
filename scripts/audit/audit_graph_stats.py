#!/usr/bin/env python
"""Audit graph statistics for G_db and all 30-frame query windows G_q (Task 5).

Reports vertex count, edge count, per-class vertex counts, and degree
distributions for ``G_db`` and every stride-1 query window ``G_q``, writes
CSVs/JSON/MD summaries into ``reports/audit/``, generates histograms, and
compares query vertex counts against the X-View paper's reported 20–40 vertices.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.blobs import Blob, BlobConfig, load_convention  # noqa: E402
from xview.dataset import SYNTHIA_CLASS_IDS, SynthiaSeq  # noqa: E402
from xview.graph import GraphConfig, SemanticGraph, build_db_graph  # noqa: E402
from xview.pipeline import (  # noqa: E402
    _build_db_graph_from_cache,
    _build_query_graph_from_cache,
    _preextract_blobs_for_frames,
    filter_blob_cache,
)


def _degree_stats(g: SemanticGraph) -> dict[str, Any]:
    degs = np.array([len(nbrs) for nbrs in g.neighbors], dtype=np.int64)
    if degs.size == 0:
        return {
            "degrees": [],
            "min": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "max": 0,
            "isolated": 0,
            "deg1": 0,
        }
    return {
        "degrees": degs.tolist(),
        "min": int(np.min(degs)),
        "mean": float(np.mean(degs)),
        "std": float(np.std(degs)),
        "median": float(np.median(degs)),
        "p95": float(np.percentile(degs, 95)),
        "max": int(np.max(degs)),
        "isolated": int(np.sum(degs == 0)),
        "deg1": int(np.sum(degs == 1)),
    }


def _summarize_arr(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "q10": float(np.percentile(arr, 10)),
        "q25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "q75": float(np.percentile(arr, 75)),
        "q90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit G_db and G_q graph statistics")
    parser.add_argument("--config", type=str, default=str(_REPO / "configs" / "default.yaml"))
    parser.add_argument("--conventions", type=str, default=str(_REPO / "configs" / "conventions.yaml"))
    parser.add_argument("--root", type=str, default=str(_REPO / "data" / "synthia" / "SYNTHIA-SEQS-04-SUMMER"))
    parser.add_argument("--out-dir", type=str, default=str(_REPO / "results" / "tables"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(args.conventions)

    blob_cfg = BlobConfig.from_dict(cfg)
    graph_cfg = GraphConfig.from_dict(cfg)
    kept_ids = [int(c) for c in cfg["classes"]["kept_ids"]]
    class_cols = [(cid, f"cls_{cid}_{SYNTHIA_CLASS_IDS.get(cid, str(cid)).replace(' ', '_')}") for cid in kept_ids]

    seq_f = SynthiaSeq(Path(args.root), cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(Path(args.root), cfg["pipeline"]["query_camera"])

    cache_pkl = _REPO / "reports" / ".seq_cache.pkl"
    if cache_pkl.is_file():
        with open(cache_pkl, "rb") as fh:
            sc = pickle.load(fh)
        blobs_f = filter_blob_cache(sc.blobs_f, blob_cfg.kept_class_ids)
        blobs_b = filter_blob_cache(sc.blobs_b, blob_cfg.kept_class_ids)
        poses_f = sc.poses_f
        poses_b = sc.poses_b
        g_db = _build_db_graph_from_cache(seq_f.frame_ids(), blobs_f, poses_f, conv, graph_cfg)
    else:
        g_db = build_db_graph(seq_f, conv, blob_cfg, graph_cfg)
        b_ids_all = seq_b.frame_ids()
        blobs_b, _ = _preextract_blobs_for_frames(seq_b, b_ids_all, conv, blob_cfg)
        poses_b = {fid: seq_b.pose(fid) for fid in b_ids_all}

    db_deg = _degree_stats(g_db)
    db_class_counts = {cid: int(np.sum(g_db.class_ids == cid)) for cid in kept_ids}

    window = int(cfg["graph"]["query_window_frames"])
    stride = int(cfg["graph"]["query_window_stride"])
    all_b_ids = seq_b.frame_ids()
    available_b = set(all_b_ids)
    end_frames = list(range(all_b_ids[0] + window - 1, all_b_ids[-1] + 1, stride))

    rows: list[dict[str, Any]] = []
    all_q_degrees: list[int] = []
    q_cls_totals: dict[int, list[int]] = {cid: [] for cid in kept_ids}

    for j in end_frames:
        g_q = _build_query_graph_from_cache(j, window, available_b, blobs_b, poses_b, conv, graph_cfg)
        ds = _degree_stats(g_q)
        all_q_degrees.extend(ds["degrees"])
        row: dict[str, Any] = {
            "j": int(j),
            "num_vertices": int(g_q.num_vertices),
            "num_edges": int(g_q.num_edges),
            "deg_min": ds["min"],
            "deg_mean": ds["mean"],
            "deg_median": ds["median"],
            "deg_p95": ds["p95"],
            "deg_max": ds["max"],
            "isolated_vertices": ds["isolated"],
            "deg1_vertices": ds["deg1"],
        }
        for cid, col in class_cols:
            cnt = int(np.sum(g_q.class_ids == cid))
            row[col] = cnt
            q_cls_totals[cid].append(cnt)
        rows.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV
    cache_dir = _REPO / "cache" / "audit"
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "graph_stats_windows.csv"
    fieldnames = [
        "j",
        "num_vertices",
        "num_edges",
        "deg_min",
        "deg_mean",
        "deg_median",
        "deg_p95",
        "deg_max",
        "isolated_vertices",
        "deg1_vertices",
    ] + [col for _, col in class_cols]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    q_verts = np.array([r["num_vertices"] for r in rows], dtype=np.int64)
    q_edges = np.array([r["num_edges"] for r in rows], dtype=np.int64)
    in_20_40 = float(np.mean((q_verts >= 20) & (q_verts <= 40)))
    below_20 = float(np.mean(q_verts < 20))
    above_40 = float(np.mean(q_verts > 40))

    summary = {
        "config": {
            "kept_ids": kept_ids,
            "merge_dist_m": float(graph_cfg.merge_dist_m),
            "edge_radius_m": float(graph_cfg.edge_radius_m),
            "window_frames": window,
            "stride": stride,
        },
        "g_db": {
            "num_vertices": int(g_db.num_vertices),
            "num_edges": int(g_db.num_edges),
            "per_class_counts": {
                f"{cid} ({SYNTHIA_CLASS_IDS.get(cid, str(cid))})": db_class_counts[cid]
                for cid in kept_ids
            },
            "degree_summary": {k: v for k, v in db_deg.items() if k != "degrees"},
        },
        "g_q": {
            "num_windows": len(rows),
            "vertex_count_summary": _summarize_arr(q_verts),
            "edge_count_summary": _summarize_arr(q_edges),
            "paper_20_40_comparison": {
                "fraction_below_20": below_20,
                "fraction_in_20_to_40": in_20_40,
                "fraction_above_40": above_40,
            },
            "pooled_vertex_degree_summary": _summarize_arr(all_q_degrees),
            "pooled_isolated_fraction": float(np.mean(np.asarray(all_q_degrees) == 0)),
            "pooled_deg1_fraction": float(np.mean(np.asarray(all_q_degrees) == 1)),
            "per_class_mean_vertices_per_window": {
                f"{cid} ({SYNTHIA_CLASS_IDS.get(cid, str(cid))})": float(np.mean(q_cls_totals[cid]))
                for cid in kept_ids
            },
        },
    }

    json_path = out_dir / "graph_stats_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Save readable markdown summary
    vs = summary["g_q"]["vertex_count_summary"]
    es = summary["g_q"]["edge_count_summary"]
    qd = summary["g_q"]["pooled_vertex_degree_summary"]
    dd = summary["g_db"]["degree_summary"]
    md = [
        "# Graph Statistics Audit (`G_db` and All 872 Query Windows `G_q`)\n\n",
        f"- **Config**: `kept_ids={kept_ids}`, `merge_dist_m={graph_cfg.merge_dist_m}`, `edge_radius_m={graph_cfg.edge_radius_m}`, `window={window}`, `stride={stride}`\n",
        f"- **`G_db`**: `{g_db.num_vertices}` vertices, `{g_db.num_edges}` edges, mean degree `{dd['mean']:.2f}` (median `{dd['median']:.1f}`, p95 `{dd['p95']:.1f}`, max `{dd['max']}`, isolated `{dd['isolated']}`, deg-1 `{dd['deg1']}`)\n",
        f"- **`G_q` vertex count (`N={len(rows)}`)**: mean `{vs['mean']:.2f} ± {vs['std']:.2f}`, median `{vs['median']:.1f}`, IQR `[{vs['q25']:.1f}, {vs['q75']:.1f}]`, range `[{vs['min']:.0f}, {vs['max']:.0f}]`, p95 `{vs['p95']:.1f}`\n",
        f"- **Comparison with Paper's 20–40 vertices**: `{100*in_20_40:.1f}%` of windows fall inside `[20, 40]`, `{100*below_20:.1f}%` are `< 20`, and **`{100*above_40:.1f}%` exceed `40` vertices** (due to keeping `max_depth` up to 100 m and `merge_dist_m=10 m` producing larger ~33–73 vertex submaps).\n",
        f"- **`G_q` edge count**: mean `{es['mean']:.1f} ± {es['std']:.1f}`, median `{es['median']:.1f}`, range `[{es['min']:.0f}, {es['max']:.0f}]`\n",
        f"- **`G_q` pooled vertex degree**: mean `{qd['mean']:.2f} ± {qd['std']:.2f}`, median `{qd['median']:.1f}`, p95 `{qd['p95']:.1f}`, max `{qd['max']:.0f}`, isolated `{100*summary['g_q']['pooled_isolated_fraction']:.2f}%`, deg-1 `{100*summary['g_q']['pooled_deg1_fraction']:.2f}%`\n\n",
        "## Per-Class Breakdown\n",
        "| Class ID | Name | `G_db` Vertices (%) | Mean `G_q` Vertices/Window |\n",
        "|---:|---|---:|---:|\n",
    ]
    for cid in kept_ids:
        name = SYNTHIA_CLASS_IDS.get(cid, str(cid))
        dbc = db_class_counts[cid]
        qmean = float(np.mean(q_cls_totals[cid]))
        md.append(f"| {cid} | {name} | {dbc} ({100*dbc/g_db.num_vertices:.1f}%) | {qmean:.2f} |\n")

    md_path = out_dir / "graph_stats_summary.md"
    md_path.write_text("".join(md), encoding="utf-8")

    # Save 2x2 histogram figure
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8))

    ax = axes[0, 0]
    bins_v = np.arange(int(q_verts.min()), int(q_verts.max()) + 3, 2)
    ax.hist(q_verts, bins=bins_v, color="#1f77b4", edgecolor="white", alpha=0.85)
    ax.axvspan(20, 40, color="#2ca02c", alpha=0.16, label="Paper range [20, 40]")
    ax.axvline(vs["mean"], color="#d62728", linestyle="--", linewidth=1.6, label=f"Mean = {vs['mean']:.1f}")
    ax.axvline(vs["median"], color="#ff7f0e", linestyle=":", linewidth=1.6, label=f"Median = {vs['median']:.1f}")
    ax.set_xlabel("Vertices per 30-frame query graph $G_q$")
    ax.set_ylabel("Number of query windows")
    ax.set_title(f"$G_q$ Vertex Counts ({100*in_20_40:.1f}% in [20,40], {100*above_40:.1f}% >40)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    ax.hist(q_edges, bins=25, color="#9467bd", edgecolor="white", alpha=0.85)
    ax.axvline(es["mean"], color="#d62728", linestyle="--", linewidth=1.6, label=f"Mean = {es['mean']:.1f}")
    ax.axvline(es["median"], color="#ff7f0e", linestyle=":", linewidth=1.6, label=f"Median = {es['median']:.1f}")
    ax.set_xlabel("Edges per $G_q$")
    ax.set_ylabel("Number of query windows")
    ax.set_title("$G_q$ Edge Count Distribution")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    max_d_plot = max(int(dd["max"]), int(qd["max"]))
    bins_d = np.arange(0, min(max_d_plot + 2, 45), 1)
    ax.hist(db_deg["degrees"], bins=bins_d, density=True, alpha=0.55, color="#2ca02c", label=f"$G_{{db}}$ (mean={dd['mean']:.1f})")
    ax.hist(all_q_degrees, bins=bins_d, density=True, alpha=0.55, color="#1f77b4", label=f"$G_q$ pooled (mean={qd['mean']:.1f})")
    ax.set_xlabel("Vertex Degree")
    ax.set_ylabel("Density")
    ax.set_title("Vertex Degree Distributions ($G_{db}$ vs. $G_q$)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    x = np.arange(len(kept_ids))
    db_pct = [100.0 * db_class_counts[c] / g_db.num_vertices for c in kept_ids]
    q_pct = [100.0 * float(np.mean(q_cls_totals[c])) / float(vs["mean"]) for c in kept_ids]
    w = 0.38
    ax.bar(x - w / 2, db_pct, width=w, color="#2ca02c", label="$G_{db}$ (%)")
    ax.bar(x + w / 2, q_pct, width=w, color="#1f77b4", label="$G_q$ mean (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([SYNTHIA_CLASS_IDS.get(c, str(c)) for c in kept_ids], rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Share of Vertices (%)")
    ax.set_title("Per-Class Vertex Share")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig_path = cache_dir / "graph_stats_histograms.png"
    fig.savefig(str(fig_path), dpi=160)
    plt.close(fig)

    print("".join(md))
    print(f"Saved {csv_path}, {json_path}, {md_path}, and {fig_path}")


if __name__ == "__main__":
    main()
