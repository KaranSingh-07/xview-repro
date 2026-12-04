#!/usr/bin/env python
"""
diagnose_matching.py – Evaluate random-walk descriptors and matching (Sec. III-C/D).

Across 100 evenly spaced query windows (each ``window`` frames ending at ``j``),
sweeps ``(n, m)`` over ``(200,3), (200,4), (200,5), (500,3), (500,5)``:
  1. Builds ``G_db`` once in the world frame from ``Omni_F``.
  2. Builds 100 query graphs ``G_q`` in their local odometry frames from ``Omni_B``.
  3. Uses ground-truth alignment ONLY during scoring to measure the fraction of
     query vertices whose top-1 DB match is within 20 m of true world location,
     compared against a random same-class baseline.
  4. Plots histograms of top-1 scores for correct vs. incorrect matches and a
     sweep summary figure in ``reports/``.
  5. Reports runtime per query window (ms).

Usage
-----
    python scripts/diagnose_matching.py \\
        [--root data/synthia/SYNTHIA-SEQS-04-SUMMER] \\
        [--config configs/default.yaml] \\
        [--conventions configs/conventions.yaml]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO / "src"))

from xview.blobs import Blob, BlobConfig, ConventionConfig, extract_blobs, load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.descriptors import DescriptorConfig, random_walk_descriptors  # noqa: E402
from xview.geometry import make_convention_matrix, transform_points  # noqa: E402
from xview.graph import (  # noqa: E402
    GraphConfig,
    SemanticGraph,
    build_db_graph,
    build_query_graph,
)
from xview.matching import DbIndex, match  # noqa: E402


def _preextract_needed_blobs(
    seq: SynthiaSeq,
    needed_ids: list[int],
    conv: ConventionConfig,
    blob_cfg: BlobConfig,
) -> dict[int, list[Blob]]:
    """Extract camera-frame blobs once for all frames needed by query windows.

    Parameters
    ----------
    seq : SynthiaSeq
        Camera sequence adapter.
    needed_ids : list[int]
        Sorted unique frame IDs to extract.
    conv : ConventionConfig
        Camera convention.
    blob_cfg : BlobConfig
        Blob extraction parameters.

    Returns
    -------
    dict[int, list[Blob]]
    """
    K = seq.K
    cache: dict[int, list[Blob]] = {}
    for idx, fid in enumerate(needed_ids):
        cid, _ = seq.labels(fid)
        depth = seq.depth_m(fid)
        cache[fid] = extract_blobs(cid, depth, K, conv, blob_cfg)
        if (idx + 1) % 150 == 0:
            print(f"  … extracted blobs for {idx + 1}/{len(needed_ids)} {seq.camera} frames")
    return cache


def _score_random_same_class(
    query_graphs: list[tuple[int, SemanticGraph, np.ndarray]],
    db_graph: SemanticGraph,
    radius_m: float,
    rng: np.random.Generator,
) -> float:
    """Compute random same-class baseline top-1 accuracy within ``radius_m``.

    Parameters
    ----------
    query_graphs : list[tuple[int, SemanticGraph, np.ndarray]]
        Each element is ``(end_frame_j, g_q, q_pos_world (N_q, 3))``.
    db_graph : SemanticGraph
        Database graph in world coordinates.
    radius_m : float
        Distance threshold in metres for a correct match.
    rng : np.random.Generator
        Explicit random number generator.

    Returns
    -------
    float
        Fraction of query vertices whose random same-class DB vertex lies
        within ``radius_m`` of ground-truth world position.
    """
    db_cls = db_graph.class_ids
    db_pos = db_graph.pos
    db_by_cls: dict[int, np.ndarray] = {
        int(c): np.where(db_cls == c)[0] for c in np.unique(db_cls)
    }

    correct = 0
    total = 0
    for _, g_q, q_pos_w in query_graphs:
        q_cls = g_q.class_ids
        for qi in range(g_q.num_vertices):
            total += 1
            pool = db_by_cls.get(int(q_cls[qi]))
            if pool is None or len(pool) == 0:
                continue
            pick = int(pool[int(rng.integers(len(pool)))])
            dist = float(np.linalg.norm(q_pos_w[qi] - db_pos[pick]))
            if dist <= radius_m:
                correct += 1

    return correct / float(total) if total > 0 else 0.0


def evaluate_nm(
    n: int,
    m: int,
    desc_cfg: DescriptorConfig,
    top_k: int,
    radius_m: float,
    db_graph: SemanticGraph,
    query_graphs: list[tuple[int, SemanticGraph, np.ndarray]],
) -> dict:
    """Run descriptor extraction + matching sweep for one ``(n, m)`` setting.

    Parameters
    ----------
    n : int
        Walks per vertex.
    m : int
        Walk length.
    desc_cfg : DescriptorConfig
        Descriptor flags (``no_backtrack``, ``exclude_dup``, ``max_attempts_mult``,
        ``encode_base``, ``seed``).
    top_k : int
        Maximum matches per query vertex.
    radius_m : float
        Ground-truth distance threshold (metres) for correct top-1 match.
    db_graph : SemanticGraph
        World-frame database graph.
    query_graphs : list[tuple[int, SemanticGraph, np.ndarray]]
        List of ``(j, g_q, q_pos_world)`` for the evaluated query windows.

    Returns
    -------
    dict
        Summary metrics, score arrays for correct/incorrect top-1 matches,
        and per-window timing.
    """
    rng = np.random.default_rng(desc_cfg.seed)
    db_desc = random_walk_descriptors(
        db_graph,
        n=n,
        m=m,
        rng=rng,
        no_backtrack=desc_cfg.no_backtrack,
        exclude_dup=desc_cfg.exclude_dup,
        max_attempts_mult=desc_cfg.max_attempts_mult,
    )
    db_index = DbIndex.build(db_desc, encode_base=desc_cfg.encode_base)
    db_cls = db_graph.class_ids
    db_pos = db_graph.pos

    correct_scores: list[float] = []
    incorrect_scores: list[float] = []
    window_times_ms: list[float] = []
    total_q = 0
    matched_q = 0

    for _, g_q, q_pos_w in query_graphs:
        N_q = g_q.num_vertices
        total_q += N_q
        if N_q == 0:
            continue

        t0 = time.perf_counter()
        q_desc = random_walk_descriptors(
            g_q,
            n=n,
            m=m,
            rng=rng,
            no_backtrack=desc_cfg.no_backtrack,
            exclude_dup=desc_cfg.exclude_dup,
            max_attempts_mult=desc_cfg.max_attempts_mult,
        )
        q_idx, db_idx, scores = match(q_desc, db_index, db_cls, k=top_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        window_times_ms.append(dt_ms)

        # Extract top-1 match per query vertex (first occurrence since match is sorted)
        top1_db = np.full(N_q, -1, dtype=np.int64)
        top1_score = np.zeros(N_q, dtype=np.float64)
        for qi, di, sc in zip(q_idx.tolist(), db_idx.tolist(), scores.tolist()):
            if top1_db[qi] == -1:
                top1_db[qi] = di
                top1_score[qi] = sc

        for qi in range(N_q):
            di = int(top1_db[qi])
            if di == -1:
                continue
            matched_q += 1
            dist = float(np.linalg.norm(q_pos_w[qi] - db_pos[di]))
            if dist <= radius_m:
                correct_scores.append(float(top1_score[qi]))
            else:
                incorrect_scores.append(float(top1_score[qi]))

    acc = len(correct_scores) / float(total_q) if total_q > 0 else 0.0
    return {
        "n": n,
        "m": m,
        "total_q": total_q,
        "matched_q": matched_q,
        "n_correct": len(correct_scores),
        "accuracy": acc,
        "correct_scores": np.asarray(correct_scores, dtype=np.float64),
        "incorrect_scores": np.asarray(incorrect_scores, dtype=np.float64),
        "mean_ms": float(np.mean(window_times_ms)) if window_times_ms else 0.0,
        "median_ms": float(np.median(window_times_ms)) if window_times_ms else 0.0,
    }


def plot_score_histograms(
    sweep_results: list[dict],
    radius_m: float,
    out_path: Path,
) -> None:
    """Save normalised histograms of top-1 scores for correct vs. incorrect matches."""
    n_cfg = len(sweep_results)
    fig, axes = plt.subplots(1, n_cfg, figsize=(4.2 * n_cfg, 4.2), sharey=True)
    if n_cfg == 1:
        axes = [axes]

    bins = np.linspace(0.0, 1.0, 21)
    for ax, res in zip(axes, sweep_results):
        c_sc = res["correct_scores"]
        i_sc = res["incorrect_scores"]
        if len(c_sc) > 0:
            ax.hist(c_sc, bins=bins, density=True, alpha=0.6, color="#2ca02c", label=f"Correct ({len(c_sc)})")
        if len(i_sc) > 0:
            ax.hist(i_sc, bins=bins, density=True, alpha=0.55, color="#d62728", label=f"Incorrect ({len(i_sc)})")
        ax.set_title(
            f"(n={res['n']}, m={res['m']})\n"
            f"Top-1 @{radius_m:.0f}m: {100.0 * res['accuracy']:.1f}%"
        )
        ax.set_xlabel("Top-1 match score")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Density")
    fig.suptitle(f"Top-1 Match Score Distributions (correct <= {radius_m:.0f} m)", y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_sweep_summary(
    sweep_results: list[dict],
    random_baseline: float,
    radius_m: float,
    out_path: Path,
) -> None:
    """Save bar chart comparing Top-1 @radius accuracy vs. random baseline and runtime."""
    labels = [f"({r['n']},{r['m']})" for r in sweep_results]
    accs = [100.0 * r["accuracy"] for r in sweep_results]
    times = [r["mean_ms"] for r in sweep_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    x = np.arange(len(labels))
    ax1.bar(x, accs, color="#1f77b4", edgecolor="black", alpha=0.85, label="X-View Top-1")
    ax1.axhline(
        100.0 * random_baseline,
        color="#d62728",
        linestyle="--",
        linewidth=1.6,
        label=f"Random same-class ({100.0 * random_baseline:.1f}%)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel(f"Top-1 within {radius_m:.0f} m (%)")
    ax1.set_xlabel("(n, m)")
    ax1.set_title("Vertex Matching Accuracy vs. Random Baseline")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax1.legend()

    ax2.bar(x, times, color="#ff7f0e", edgecolor="black", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Runtime per window (ms)")
    ax2.set_xlabel("(n, m)")
    ax2.set_title("Descriptor + Matching Runtime per 30-Frame Window")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    """Run matching diagnostics over 100 query windows and 5 (n, m) configurations."""
    parser = argparse.ArgumentParser(description="Diagnose X-View descriptor matching")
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
    desc_cfg = DescriptorConfig.from_dict(cfg)

    m_cfg = cfg["matching"]
    top_k = int(m_cfg["top_k"])
    n_windows = int(m_cfg["diag_num_windows"])
    radius_m = float(m_cfg["diag_correct_radius_m"])
    sweep_pairs = [(int(pair[0]), int(pair[1])) for pair in m_cfg["diag_sweep"]]
    window = int(cfg["graph"]["query_window_frames"])

    print("Config parameters:")
    print(f"  blobs       = {blob_cfg}")
    print(f"  graph       = {graph_cfg}")
    print(f"  descriptors = {desc_cfg}")
    print(f"  matching    = top_k={top_k}, n_windows={n_windows}, radius_m={radius_m}, sweep={sweep_pairs}")

    root = Path(args.root)
    seq_f = SynthiaSeq(root, cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(root, cfg["pipeline"]["query_camera"])

    print("\nBuilding G_db …")
    db_graph = build_db_graph(seq_f, conv, blob_cfg, graph_cfg)
    print(f"  G_db: V={db_graph.num_vertices}, E={db_graph.num_edges}")

    all_b_ids = seq_b.frame_ids()
    min_j = all_b_ids[0] + window - 1
    max_j = all_b_ids[-1]
    end_frames = np.linspace(min_j, max_j, n_windows, dtype=int).tolist()

    needed_b: set[int] = set()
    for j in end_frames:
        needed_b.update(range(j - window + 1, j + 1))
    needed_b_list = sorted(fid for fid in needed_b if fid in set(all_b_ids))

    print(f"\nPre-extracting {len(needed_b_list)} {seq_b.camera} frames for {len(end_frames)} query windows …")
    b_blobs = _preextract_needed_blobs(seq_b, needed_b_list, conv, blob_cfg)

    P4 = make_convention_matrix(conv.P)
    query_graphs: list[tuple[int, SemanticGraph, np.ndarray]] = []
    for j in end_frames:
        g_q = build_query_graph(
            seq_b, j, window, conv, blob_cfg, graph_cfg, precomputed_blobs=b_blobs,
        )
        first = j - window + 1
        # Ground-truth world alignment used ONLY for final scoring
        T_world_local = seq_b.pose(first) @ P4
        q_pos_world = transform_points(T_world_local, g_q.pos) if g_q.num_vertices > 0 else np.empty((0, 3))
        query_graphs.append((j, g_q, q_pos_world))

    rng_base = np.random.default_rng(desc_cfg.seed)
    rand_acc = _score_random_same_class(query_graphs, db_graph, radius_m, rng_base)
    print(f"\nRandom same-class baseline @{radius_m:.0f}m: {100.0 * rand_acc:.2f}%")

    sweep_results: list[dict] = []
    print(f"\n{'='*92}")
    print(
        f"{'(n, m)':<10} {'Top1@20m':>10} {'RandBase':>10} "
        f"{'CorrSc(mean/med)':>18} {'IncorrSc(mean/med)':>20} {'ms/win':>10}"
    )
    print(f"{'='*92}")

    for n, m in sweep_pairs:
        res = evaluate_nm(n, m, desc_cfg, top_k, radius_m, db_graph, query_graphs)
        sweep_results.append(res)

        c_sc = res["correct_scores"]
        i_sc = res["incorrect_scores"]
        c_str = f"{c_sc.mean():.3f}/{np.median(c_sc):.3f}" if len(c_sc) else "n/a"
        i_str = f"{i_sc.mean():.3f}/{np.median(i_sc):.3f}" if len(i_sc) else "n/a"
        print(
            f"({n:>3},{m})    {100.0 * res['accuracy']:>9.2f}% {100.0 * rand_acc:>9.2f}% "
            f"{c_str:>18} {i_str:>20} {res['mean_ms']:>9.2f}"
        )

    report_dir = _REPO / "reports"
    plot_score_histograms(
        sweep_results,
        radius_m,
        report_dir / "matching_score_histograms.png",
    )
    plot_sweep_summary(
        sweep_results,
        rand_acc,
        radius_m,
        report_dir / "matching_sweep_summary.png",
    )


if __name__ == "__main__":
    main()
