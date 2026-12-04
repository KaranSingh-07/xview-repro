#!/usr/bin/env python
"""Task B4: Run ablations 6a, 6b, 6c, 6e across 5 seeds (0..4) via ``run_evaluation``.

Deduplicates identical default configs (n=200/m=4 == L=30 == merge=10m == all)
across the 10 unique runtime settings x 5 seeds = 50 runs at stride=2, executes
with <= 5 parallel workers (each single-threaded BLAS), computes 5-seed mean +/- std
and synchronized block-bootstrap 95% CIs, compares against Phase 2A seed=42, and
applies the non-overlapping 95% CI rule.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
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
from xview.metrics import export_results_csv, precision_at_recall  # noqa: E402
from xview.pipeline import run_evaluation  # noqa: E402

_TABLES = _REPO / "results" / "tables"
_CACHE = _REPO / "cache" / "audit"
_WORKER_STATE: dict[str, Any] = {}

LOC_THRESH_M = 20.0
BLOCK_LEN_STRIDE2 = 15
N_BOOT = 1000
BOOT_SEED = 2026


def _init_worker(repo_str: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    repo = Path(repo_str)
    with open(repo / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(repo / "configs" / "conventions.yaml")
    data_root = repo / cfg["dataset"]["root"]
    seq_f = SynthiaSeq(data_root, cfg["pipeline"]["db_camera"])
    seq_b = SynthiaSeq(data_root, cfg["pipeline"]["query_camera"])
    with open(repo / "reports" / ".seq_cache.pkl", "rb") as fh:
        seq_cache = pickle.load(fh)
    _WORKER_STATE["cfg"] = cfg
    _WORKER_STATE["conv"] = conv
    _WORKER_STATE["seq_f"] = seq_f
    _WORKER_STATE["seq_b"] = seq_b
    _WORKER_STATE["seq_cache"] = seq_cache


def _build_unique_specs(cfg: dict) -> list[tuple[str, dict[str, Any]]]:
    stride = int(cfg["ablations"]["stride"])
    return [
        ("default_s2", {"stride": stride}),
        ("6a_n200_m3", {"stride": stride, "n_walks": 200, "walk_length": 3}),
        ("6a_n200_m5", {"stride": stride, "n_walks": 200, "walk_length": 5}),
        ("6a_n500_m3", {"stride": stride, "n_walks": 500, "walk_length": 3}),
        ("6a_n500_m5", {"stride": stride, "n_walks": 500, "walk_length": 5}),
        ("6b_L15", {"stride": stride, "query_window_frames": 15}),
        ("6c_merge5", {"stride": stride, "merge_dist_m": 5.0}),
        ("6c_merge20", {"stride": stride, "merge_dist_m": 20.0}),
        ("6e_static", {"stride": stride, "kept_ids": [int(x) for x in cfg["ablations"]["class_groups"]["static"]]}),
        ("6e_dynamic", {"stride": stride, "kept_ids": [int(x) for x in cfg["ablations"]["class_groups"]["dynamic"]]}),
    ]


def _run_one(task: tuple[str, dict[str, Any], int, str]) -> tuple[str, int, str]:
    key, ov, seed, out_dir_str = task
    out_csv = Path(out_dir_str) / f"ab_{key}_seed{seed}.csv"
    if out_csv.is_file():
        return key, seed, str(out_csv)

    c = copy.deepcopy(_WORKER_STATE["cfg"])
    c["descriptors"]["seed"] = int(seed)
    c["pipeline"]["seed"] = int(seed)
    c["graph"]["query_window_stride"] = int(ov["stride"])
    if "n_walks" in ov:
        c["descriptors"]["n_walks"] = int(ov["n_walks"])
    if "walk_length" in ov:
        c["descriptors"]["walk_length"] = int(ov["walk_length"])
    if "query_window_frames" in ov:
        c["graph"]["query_window_frames"] = int(ov["query_window_frames"])
    if "merge_dist_m" in ov:
        c["graph"]["merge_dist_m"] = float(ov["merge_dist_m"])
    if "kept_ids" in ov:
        c["classes"]["kept_ids"] = list(ov["kept_ids"])

    results, _ = run_evaluation(
        _WORKER_STATE["seq_f"],
        _WORKER_STATE["seq_b"],
        c,
        _WORKER_STATE["conv"],
        seq_cache=_WORKER_STATE["seq_cache"],
        measure_blob_time=False,
    )
    export_results_csv(results, out_csv)
    return key, seed, str(out_csv)


def _pr_curve_general(
    errors: np.ndarray,
    gate: np.ndarray,
    score: np.ndarray,
    recall_over_correct: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    pos = errors <= LOC_THRESH_M
    denom = int(np.sum(pos)) if recall_over_correct else len(errors)
    if denom == 0 or not np.any(gate):
        return np.array([1.0, 0.0]), np.array([0.0, 0.0])

    valid_scores = score[gate]
    order = np.argsort(-valid_scores, kind="mergesort")
    g_sorted = np.flatnonzero(gate)[order]
    s_sorted = valid_scores[order]
    pos_sorted = pos[g_sorted].astype(np.int64)
    tp_cum = np.cumsum(pos_sorted)
    n_cum = np.arange(1, len(pos_sorted) + 1)
    # Keep last index of each distinct score threshold
    _, last_idx = np.unique(s_sorted[::-1], return_index=True)
    take = len(s_sorted) - 1 - np.sort(last_idx)[::-1]
    ps = tp_cum[take] / n_cum[take]
    rs = tp_cum[take] / float(denom)
    if rs[0] > 0.0:
        ps = np.concatenate([[1.0], ps])
        rs = np.concatenate([[0.0], rs])
    return ps, rs


def _auc(r: np.ndarray, p: np.ndarray) -> float:
    if len(r) < 2:
        return float("nan")
    order = np.argsort(r)
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(p[order], r[order]))


def _block_boot_idx(n: int, block_len: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / float(block_len)))
    starts = rng.integers(0, n, size=(n_resamples, n_blocks))
    offsets = np.arange(block_len, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    return idx.reshape(n_resamples, n_blocks * block_len)[:, :n]


def _load_seed_csv(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path, "r", encoding="utf-8")))
    return {
        "j": np.array([int(r["j"]) for r in rows], dtype=np.int64),
        "n_q_vertices": np.array([int(r["n_q_vertices"]) for r in rows], dtype=np.int64),
        "n_inliers": np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64),
        "s": np.array([float(r["s"]) for r in rows], dtype=np.float64),
        "error_m": np.array([float(r["error_m"]) for r in rows], dtype=np.float64),
    }


def _summarize_setting(
    ab: str,
    setting: str,
    key: str,
    raw_dir: Path,
    p2a_lookup: dict[tuple[str, str], dict[str, str]],
) -> dict[str, Any]:
    seeds_d = [_load_seed_csv(raw_dir / f"ab_{key}_seed{s}.csv") for s in range(5)]
    n_q = len(seeds_d[0]["j"])
    rng = np.random.default_rng(BOOT_SEED)
    bidx = _block_boot_idx(n_q, BLOCK_LEN_STRIDE2, N_BOOT, rng)

    acc20s = [float(np.mean(d["error_m"] <= LOC_THRESH_M)) for d in seeds_d]
    med_errs = [float(np.median(d["error_m"])) for d in seeds_d]
    mean_vqs = [float(np.mean(d["n_q_vertices"])) for d in seeds_d]

    inl_aucs, inl_p02s, inl_p03s = [], [], []
    s_aucs, s_p02s = [], []
    for d in seeds_d:
        fin = np.isfinite(d["s"])
        ip, ir = _pr_curve_general(d["error_m"], fin, d["n_inliers"].astype(np.float64), True)
        inl_aucs.append(_auc(ir, ip))
        lv_i = precision_at_recall(ip, ir, [0.2, 0.3])
        inl_p02s.append(float(lv_i[0]))
        inl_p03s.append(float(lv_i[1]))

        sp, sr = _pr_curve_general(d["error_m"], fin, -d["s"], True)
        s_aucs.append(_auc(sr, sp))
        lv_s = precision_at_recall(sp, sr, [0.2])
        s_p02s.append(float(lv_s[0]))

    # Synchronized circular block bootstrap over seed-mean Acc@20m and seed-mean n_inliers PR AUC
    ok_mat = np.stack([(d["error_m"] <= LOC_THRESH_M).astype(np.float64) for d in seeds_d], axis=0)
    b_acc = np.empty(N_BOOT, dtype=np.float64)
    b_inl_auc = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        ix = bidx[b]
        b_acc[b] = float(np.mean(ok_mat[:, ix]))
        aucs_b = []
        for d in seeds_d:
            fin_b = np.isfinite(d["s"][ix])
            ip_b, ir_b = _pr_curve_general(d["error_m"][ix], fin_b, d["n_inliers"][ix].astype(np.float64), True)
            aucs_b.append(_auc(ir_b, ip_b))
        b_inl_auc[b] = float(np.nanmean(aucs_b))

    acc_lo, acc_hi = np.nanpercentile(b_acc, [2.5, 97.5])
    auc_lo, auc_hi = np.nanpercentile(b_inl_auc, [2.5, 97.5])

    p2a = p2a_lookup.get((ab, setting), {})
    return {
        "ablation": ab,
        "setting": setting,
        "source_key": key,
        "n_queries": n_q,
        "mean_q_vertices": float(np.mean(mean_vqs)),
        "acc20_5seed_mean": float(np.mean(acc20s)),
        "acc20_5seed_std": float(np.std(acc20s, ddof=1)),
        "acc20_ci95_lo": float(acc_lo),
        "acc20_ci95_hi": float(acc_hi),
        "median_error_m_mean": float(np.mean(med_errs)),
        "inlier_pr_auc_mean": float(np.mean(inl_aucs)),
        "inlier_pr_auc_std": float(np.std(inl_aucs, ddof=1)),
        "inlier_pr_auc_ci95_lo": float(auc_lo),
        "inlier_pr_auc_ci95_hi": float(auc_hi),
        "inlier_p_at_r02_mean": float(np.mean(inl_p02s)),
        "inlier_p_at_r03_mean": float(np.mean(inl_p03s)),
        "s_pr_auc_mean": float(np.mean(s_aucs)),
        "s_p_at_r02_mean": float(np.mean(s_p02s)),
        "p2a_seed42_acc20": float(p2a["acc20_all"]) if p2a else float("nan"),
        "p2a_seed42_inlier_pr_auc": float(p2a["inlier_pr_auc_correct"]) if p2a else float("nan"),
        "paper_stated_trend": p2a.get("paper_stated_trend", "") if p2a else "",
    }


def _ci_disjoint(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> bool:
    return (a_lo > b_hi) or (b_lo > a_hi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Task B4 5-seed ablation runner & analyzer")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    raw_dir = _CACHE / "ablation_5seed_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    specs = _build_unique_specs(cfg)
    tasks = [(key, ov, seed, str(raw_dir)) for key, ov in specs for seed in range(5)]

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(args.workers, 5),
        initializer=_init_worker,
        initargs=(str(_REPO),),
    ) as ex:
        list(ex.map(_run_one, tasks))

    p2a_rows = list(csv.DictReader(open(_TABLES / "q2b_ablation_summary.csv", "r", encoding="utf-8")))
    p2a_lookup = {(r["ablation"], r["setting"]): r for r in p2a_rows}

    ab_map = [
        ("6a", "n=200, m=3", "6a_n200_m3"),
        ("6a", "n=200, m=4", "default_s2"),
        ("6a", "n=200, m=5", "6a_n200_m5"),
        ("6a", "n=500, m=3", "6a_n500_m3"),
        ("6a", "n=500, m=5", "6a_n500_m5"),
        ("6b", "L=15 frames", "6b_L15"),
        ("6b", "L=30 frames", "default_s2"),
        ("6c", "merge=5m", "6c_merge5"),
        ("6c", "merge=10m", "default_s2"),
        ("6c", "merge=20m", "6c_merge20"),
        ("6e", "static", "6e_static"),
        ("6e", "dynamic", "6e_dynamic"),
        ("6e", "all", "default_s2"),
    ]
    summary_rows = [_summarize_setting(ab, st, key, raw_dir, p2a_lookup) for ab, st, key in ab_map]

    # Assess statistical conclusiveness within each panel via non-overlapping 95% CIs
    by_ab: dict[str, list[dict[str, Any]]] = {}
    for r in summary_rows:
        by_ab.setdefault(r["ablation"], []).append(r)

    verdicts: dict[str, str] = {}
    for ab, grp in by_ab.items():
        # Compare best Acc@20m vs rest, and best inlier PR AUC vs rest
        best_acc = max(grp, key=lambda x: x["acc20_5seed_mean"])
        disjoint_acc = [
            x["setting"]
            for x in grp
            if x["setting"] != best_acc["setting"]
            and _ci_disjoint(best_acc["acc20_ci95_lo"], best_acc["acc20_ci95_hi"], x["acc20_ci95_lo"], x["acc20_ci95_hi"])
        ]
        overlap_acc = [
            x["setting"]
            for x in grp
            if x["setting"] != best_acc["setting"]
            and not _ci_disjoint(best_acc["acc20_ci95_lo"], best_acc["acc20_ci95_hi"], x["acc20_ci95_lo"], x["acc20_ci95_hi"])
        ]
        verdicts[ab] = (
            f"Best Acc@20m = {best_acc['setting']} ({best_acc['acc20_5seed_mean']*100:.2f}%, "
            f"95% CI [{best_acc['acc20_ci95_lo']*100:.2f}%, {best_acc['acc20_ci95_hi']*100:.2f}%]); "
            f"disjoint (conclusive) vs: {disjoint_acc if disjoint_acc else 'none'}; "
            f"overlapping (inconclusive) vs: {overlap_acc if overlap_acc else 'none'}"
        )

    out_csv = _TABLES / "b4_ablation_5seed_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md = [
        "# Task B4: 5-Seed Ablation Summary (`6a`, `6b`, `6c`, `6e`, `stride=2`)",
        "",
        "- **Entry point**: canonical `xview.pipeline.run_evaluation` over `seeds 0..4` (`N=5` seeds per setting, block-bootstrap `L=15`, `B=1000`)",
        "- **Rule**: pairwise differences are **conclusive** only when synchronized block-bootstrap 95% CIs are **non-overlapping**.",
        "",
        "| Ablation | Setting | `Acc@20m` (5-seed mean ± std) | `Acc@20m` 95% CI | `n_inliers` PR AUC (± std) | PR AUC 95% CI | P@R=0.20 | Phase 2A (`seed=42`) `Acc@20m` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['ablation']} | {r['setting']} | "
            f"{r['acc20_5seed_mean']*100:.2f}% ± {r['acc20_5seed_std']*100:.2f}% | "
            f"[{r['acc20_ci95_lo']*100:.2f}%, {r['acc20_ci95_hi']*100:.2f}%] | "
            f"{r['inlier_pr_auc_mean']:.4f} ± {r['inlier_pr_auc_std']:.4f} | "
            f"[{r['inlier_pr_auc_ci95_lo']:.4f}, {r['inlier_pr_auc_ci95_hi']:.4f}] | "
            f"{r['inlier_p_at_r02_mean']*100:.2f}% | {r['p2a_seed42_acc20']*100:.2f}% |"
        )
    md.extend(["", "## Panel Conclusiveness (Non-Overlapping 95% CI Rule)", ""])
    for ab, v in verdicts.items():
        md.append(f"- **Fig. {ab}**: {v}")
    md.append("")
    md_path = _CACHE / "b4_ablation_5seed.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Saved {out_csv} and {md_path}")


if __name__ == "__main__":
    main()
