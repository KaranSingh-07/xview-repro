#!/usr/bin/env python
"""
run_eval.py – Run end-to-end X-View localisation evaluation (Sec. IV-C).

Builds ``G_db`` once, evaluates query windows across ``Omni_B`` (with
configurable stride and optional ``--max_queries`` for smoke tests), logs
every config parameter, exports per-query CSV results, and prints the
Sec. IV-C metrics summary.

Usage
-----
    python scripts/run_eval.py \\
        [--root data/synthia/SYNTHIA-SEQS-04-SUMMER] \\
        [--config configs/default.yaml] \\
        [--conventions configs/conventions.yaml] \\
        [--out reports/eval_stage_a.csv] \\
        [--max_queries 10] \\
        [--backend stage_a]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO / "src"))

from xview.backend import localize_query_stage_a  # noqa: E402
from xview.blobs import load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.metrics import export_results_csv  # noqa: E402
from xview.pipeline import run_evaluation  # noqa: E402


def main() -> None:
    """Run X-View evaluation CLI."""
    parser = argparse.ArgumentParser(description="Run X-View localisation evaluation")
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
    parser.add_argument(
        "--out",
        type=str,
        default=str(_REPO / "reports" / "eval_results.csv"),
    )
    parser.add_argument(
        "--max_queries",
        type=int,
        default=None,
        help="Optional cap on number of query windows (for smoke tests)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["stage_a", "stage_b"],
        help="Override backend.mode from config",
    )
    args = parser.parse_args()

    with open(args.config, "r") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(args.conventions)

    mode = args.backend if args.backend is not None else cfg["backend"]["mode"]
    cfg["backend"]["mode"] = mode

    if mode == "stage_a":
        solver = localize_query_stage_a
    elif mode == "stage_b":
        from xview.backend import localize_query_stage_b
        solver = localize_query_stage_b
    else:
        raise ValueError(f"Unknown backend mode: {mode!r}")

    print("Config parameters:")
    for section in ("blobs", "graph", "descriptors", "matching", "backend", "evaluation"):
        print(f"  {section}: {cfg[section]}")

    root = Path(args.root)
    if not root.is_dir():
        sys.stderr.write(f"Dataset not found at {root}; see README, section Setup\n")
        sys.exit(1)
    seq_f = SynthiaSeq(root, cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(root, cfg["pipeline"]["query_camera"])

    results, summary = run_evaluation(
        seq_f,
        seq_b,
        cfg,
        conv,
        max_queries=args.max_queries,
        backend_fn=solver,
    )

    out_path = Path(args.out)
    export_results_csv(results, out_path)

    # Save config + summary alongside CSV
    meta_path = out_path.with_suffix(".summary.yaml")
    with open(meta_path, "w") as fh:
        yaml.dump({"config": cfg, "summary": summary}, fh, sort_keys=False)

    print(f"\nEvaluated {summary['n_queries']} query windows ({mode})")
    print(f"  G_db: V={summary['db_vertices']}, E={summary['db_edges']} (built in {summary['db_build_s']:.2f} s)")
    print(f"  Accepted (>=3 inliers): {100.0 * summary['accepted_fraction']:.1f}%")
    print("  Success curve:")
    for d, rate in summary["success_at_d"].items():
        print(f"    <= {d:4.1f} m : {100.0 * rate:6.2f}%")
    print(f"  Precision @ Recall (t_L={summary['t_L_m']:.1f} m):")
    for r_lvl, p_val in summary["precision_at_recall"].items():
        p_str = f"{100.0 * p_val:6.2f}%" if p_val == p_val else "   n/a"
        print(f"    R={r_lvl:.2f} : P={p_str}")
    print(
        f"  Mean timings (ms/query): graph={summary['mean_t_graph_ms']:.1f}, "
        f"desc={summary['mean_t_desc_ms']:.1f}, match={summary['mean_t_match_ms']:.1f}, "
        f"backend={summary['mean_t_backend_ms']:.1f}, total={summary['mean_t_total_ms']:.1f}"
    )
    print(f"Saved CSV to {out_path}")
    print(f"Saved summary to {meta_path}")


if __name__ == "__main__":
    main()
