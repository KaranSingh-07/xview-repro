#!/usr/bin/env python
"""
viz_graph.py – Visualise semantic graphs and query-window vertex counts (Sec. III-B).

Generates four figures in ``reports/``:
  1. ``graph_single_frame.png``      – Top-down (X–Z) semantic graph for frame 0 of Omni_F.
  2. ``graph_query_window.png``      – Top-down (X–Z) 30-frame local query graph G_q (Omni_B, j=0).
  3. ``graph_db_stretch.png``        – Top-down (X–Z) stretch of G_db (like Fig. 3 in paper).
  4. ``query_window_vertex_hist.png``– Histogram of vertex counts across all 30-frame query windows.

Usage
-----
    python scripts/viz_graph.py \\
        [--root data/synthia/SYNTHIA-SEQS-04-SUMMER] \\
        [--config configs/default.yaml] \\
        [--conventions configs/conventions.yaml]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO / "src"))

from xview.blobs import Blob, BlobConfig, ConventionConfig, extract_blobs, load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.geometry import make_convention_matrix  # noqa: E402
from xview.graph import (  # noqa: E402
    GraphConfig,
    SemanticGraph,
    build_db_graph,
    build_query_graph,
)


# Discrete colour palette for the 8 X-View classes (tab10 subset)
_CLASS_COLOURS: list[str] = [
    "#1f77b4",  # Building
    "#7f7f7f",  # Road
    "#c7c7c7",  # Sidewalk
    "#8c564b",  # Fence
    "#2ca02c",  # Vegetation
    "#ff7f0e",  # Pole
    "#d62728",  # Car
    "#e377c2",  # Traffic-sign
]


def plot_graph_topdown(
    graph: SemanticGraph,
    kept_ids: list[int],
    class_names: list[str],
    title: str,
    out_path: Path,
    trajectory_xz: np.ndarray | None = None,
) -> None:
    """Save a top-down (world/local X–Z) plot of vertices coloured by class and edges.

    Parameters
    ----------
    graph : SemanticGraph
        Scene graph whose ``pos`` uses X and Z as the two horizontal axes.
    kept_ids : list[int]
        Ordered kept semantic class IDs matching ``class_names``.
    class_names : list[str]
        Human-readable names for the kept semantic classes.
    title : str
        Figure title.
    out_path : Path
        Output PNG file path.
    trajectory_xz : np.ndarray | None, shape (M, 2)
        Optional camera trajectory ``(X, Z)`` in metres to overlay.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    pos = graph.pos
    cids = graph.class_ids
    nbrs = graph.neighbors

    # Draw edges first
    if graph.num_vertices > 0:
        segments = []
        for u, u_nbrs in enumerate(nbrs):
            for v in u_nbrs:
                if u < v:
                    segments.append([(pos[u, 0], pos[u, 2]), (pos[v, 0], pos[v, 2])])
        if segments:
            lc = LineCollection(segments, colors="#999999", linewidths=0.5, alpha=0.45, zorder=1)
            ax.add_collection(lc)

    # Draw trajectory if provided
    if trajectory_xz is not None and len(trajectory_xz) > 1:
        ax.plot(
            trajectory_xz[:, 0],
            trajectory_xz[:, 1],
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="Camera trajectory",
            zorder=2,
        )

    # Draw vertices grouped by semantic class
    for idx, (cid, name) in enumerate(zip(kept_ids, class_names)):
        mask = cids == cid
        if not np.any(mask):
            continue
        colour = _CLASS_COLOURS[idx % len(_CLASS_COLOURS)]
        ax.scatter(
            pos[mask, 0],
            pos[mask, 2],
            c=colour,
            s=28,
            edgecolors="black",
            linewidths=0.3,
            label=f"{name} ({int(mask.sum())})",
            zorder=3,
        )

    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title(f"{title}\n(V={graph.num_vertices}, E={graph.num_edges})")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}  (V={graph.num_vertices}, E={graph.num_edges})")


def plot_vertex_histogram(
    vertex_counts: np.ndarray,
    window: int,
    stride: int,
    out_path: Path,
) -> None:
    """Save a histogram of vertex counts per query window across all windows.

    Parameters
    ----------
    vertex_counts : np.ndarray, shape (W,), dtype int
        Number of vertices in each evaluated query window.
    window : int
        Frames per query window.
    stride : int
        Step size between consecutive query windows.
    out_path : Path
        Output PNG file path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.arange(
        int(vertex_counts.min()),
        int(vertex_counts.max()) + 2,
        max(1, (int(vertex_counts.max()) - int(vertex_counts.min())) // 25),
    )
    ax.hist(vertex_counts, bins=bins, color="#1f77b4", edgecolor="black", alpha=0.85)
    med = float(np.median(vertex_counts))
    mean = float(np.mean(vertex_counts))
    ax.axvline(med, color="#d62728", linestyle="--", linewidth=1.5, label=f"Median = {med:.1f}")
    ax.axvline(mean, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Mean = {mean:.1f}")

    ax.set_xlabel("Vertices per query graph $G_q$")
    ax.set_ylabel("Number of windows")
    ax.set_title(
        f"Vertices per {window}-frame query window "
        f"(N_windows={len(vertex_counts)}, stride={stride})"
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(
        f"Saved {out_path}  "
        f"(windows={len(vertex_counts)}, min={vertex_counts.min()}, "
        f"med={med:.1f}, max={vertex_counts.max()})"
    )


def preextract_all_blobs(
    seq: SynthiaSeq,
    conv: ConventionConfig,
    blob_cfg: BlobConfig,
) -> dict[int, list[Blob]]:
    """Extract camera-frame blobs once per frame for fast sliding-window graphs.

    Parameters
    ----------
    seq : SynthiaSeq
        Camera sequence adapter.
    conv : ConventionConfig
        Camera convention.
    blob_cfg : BlobConfig
        Blob extraction configuration.

    Returns
    -------
    dict[int, list[Blob]]
        Mapping ``frame_id -> list[Blob]``.
    """
    K = seq.K
    cache: dict[int, list[Blob]] = {}
    ids = seq.frame_ids()
    for idx, fid in enumerate(ids):
        cid, _ = seq.labels(fid)
        depth = seq.depth_m(fid)
        cache[fid] = extract_blobs(cid, depth, K, conv, blob_cfg)
        if (idx + 1) % 150 == 0:
            print(f"  … extracted blobs for {idx + 1}/{len(ids)} {seq.camera} frames")
    return cache


def main() -> None:
    """Build single-frame, 30-frame query, and G_db graphs and save all plots."""
    parser = argparse.ArgumentParser(description="Visualise X-View semantic graphs")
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
    blob_cfg = BlobConfig.from_dict(cfg)
    graph_cfg = GraphConfig.from_dict(cfg)

    kept_ids = [int(c) for c in cfg["classes"]["kept_ids"]]
    class_names = [str(n) for n in cfg["classes"]["names"]]
    window = int(cfg["graph"]["query_window_frames"])
    stride = int(cfg["graph"]["query_window_stride"])
    db_viz_n = int(cfg["graph"]["db_viz_num_frames"])

    print("Config parameters:")
    print(f"  blobs = {blob_cfg}")
    print(f"  graph = {graph_cfg}")
    print(f"  query_window_frames = {window}, stride = {stride}, db_viz_num_frames = {db_viz_n}")
    print(f"  convention = depth_mode:{conv.depth_mode}")

    root = Path(args.root)
    seq_f = SynthiaSeq(root, cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(root, cfg["pipeline"]["query_camera"])
    report_dir = _REPO / "reports"

    # 1. Single frame (Omni_F frame 0 in world frame)
    g_single = build_db_graph(seq_f, conv, blob_cfg, graph_cfg, frame_ids=[0])
    plot_graph_topdown(
        g_single,
        kept_ids,
        class_names,
        f"{seq_f.camera} single frame (frame 0, world frame)",
        report_dir / "graph_single_frame.png",
    )

    # 2. Stretch of G_db (like Fig. 3)
    db_ids = seq_f.frame_ids()[:db_viz_n]
    g_db_stretch = build_db_graph(seq_f, conv, blob_cfg, graph_cfg, frame_ids=db_ids)
    traj_db = np.array([[seq_f.pose(fid)[0, 3], seq_f.pose(fid)[2, 3]] for fid in db_ids])
    plot_graph_topdown(
        g_db_stretch,
        kept_ids,
        class_names,
        f"G_db stretch ({seq_f.camera} frames 0..{db_ids[-1]}, world frame)",
        report_dir / "graph_db_stretch.png",
        trajectory_xz=traj_db,
    )

    # 3. Pre-extract Omni_B blobs once, then build 30-frame query graph & histogram
    print(f"Pre-extracting {seq_b.camera} blobs across all frames …")
    b_blobs = preextract_all_blobs(seq_b, conv, blob_cfg)

    q_end = window - 1  # frames 0 .. window-1 (j - window + 1 .. j)
    g_q0 = build_query_graph(
        seq_b, q_end, window, conv, blob_cfg, graph_cfg, precomputed_blobs=b_blobs,
    )
    P4 = make_convention_matrix(conv.P)
    from xview.geometry import invert
    T_w_0 = seq_b.pose(0) @ P4
    T_loc_w = invert(T_w_0)
    traj_q0 = np.array([
        [(T_loc_w @ (seq_b.pose(fid) @ P4))[0, 3],
         (T_loc_w @ (seq_b.pose(fid) @ P4))[2, 3]]
        for fid in range(0, q_end + 1)
    ])
    plot_graph_topdown(
        g_q0,
        kept_ids,
        class_names,
        f"{seq_b.camera} {window}-frame query graph G_q (j={q_end}, frames 0..{q_end}, local frame)",
        report_dir / "graph_query_window.png",
        trajectory_xz=traj_q0,
    )

    # 4. Histogram of vertices per query window over all windows [j - window + 1 .. j]
    all_b_ids = seq_b.frame_ids()
    min_j = all_b_ids[0] + window - 1
    max_j = all_b_ids[-1]
    end_frames = list(range(min_j, max_j + 1, stride))
    counts = np.empty(len(end_frames), dtype=np.int32)
    for i, j in enumerate(end_frames):
        gq = build_query_graph(
            seq_b, j, window, conv, blob_cfg, graph_cfg, precomputed_blobs=b_blobs,
        )
        counts[i] = gq.num_vertices

    plot_vertex_histogram(
        counts,
        window,
        stride,
        report_dir / "query_window_vertex_hist.png",
    )


if __name__ == "__main__":
    main()
