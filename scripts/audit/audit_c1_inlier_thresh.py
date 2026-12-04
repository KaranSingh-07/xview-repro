#!/usr/bin/env python
"""Task C1: Sensitivity to ``backend.inlier_thresh_m`` in {5, 10, 15, 20} (5 seeds, Dev vs Held-Out).

Runs {10, 15, 20} m across seeds 0..4 via ``xview.pipeline.run_evaluation`` (using
``<= 5`` parallel workers) and reuses canonical baseline CSVs for 5.0 m.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
_REF = _REPO / "results" / "reference"
_CACHE = _REPO / "cache" / "sensitivity"
_WORKER_STATE: dict[str, Any] = {}

LOC_THRESH_M = 20.0
BLOCK_LEN = 30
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


def _run_one(task: tuple[float, int, str]) -> str:
    thresh_m, seed, raw_dir_str = task
    out_csv = Path(raw_dir_str) / f"c1_thresh{int(thresh_m)}_seed{seed}.csv"
    if out_csv.is_file():
        return str(out_csv)

    c = copy.deepcopy(_WORKER_STATE["cfg"])
    c["descriptors"]["seed"] = int(seed)
    c["pipeline"]["seed"] = int(seed)
    c["backend"]["inlier_thresh_m"] = float(thresh_m)
    results, _ = run_evaluation(
        _WORKER_STATE["seq_f"],
        _WORKER_STATE["seq_b"],
        c,
        _WORKER_STATE["conv"],
        seq_cache=_WORKER_STATE["seq_cache"],
        measure_blob_time=False,
    )
    export_results_csv(results, out_csv)
    return str(out_csv)


def _load_csv(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path, "r", encoding="utf-8")))
    return {
        "j": np.array([int(r["j"]) for r in rows], dtype=np.int64),
        "n_inliers": np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64),
        "s": np.array([float(r["s"]) for r in rows], dtype=np.float64),
        "error_m": np.array([float(r["error_m"]) for r in rows], dtype=np.float64),
    }


def _pr_curve_general(errors: np.ndarray, gate: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = errors <= LOC_THRESH_M
    denom = int(np.sum(pos))
    if denom == 0 or not np.any(gate):
        return np.array([1.0, 0.0]), np.array([0.0, 0.0])
    valid_scores = score[gate]
    order = np.argsort(-valid_scores, kind="mergesort")
    g_sorted = np.flatnonzero(gate)[order]
    s_sorted = valid_scores[order]
    pos_sorted = pos[g_sorted].astype(np.int64)
    tp_cum = np.cumsum(pos_sorted)
    n_cum = np.arange(1, len(pos_sorted) + 1)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Task C1 inlier_thresh_m sensitivity")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    raw_dir = _CACHE / "c1_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(t, s, str(raw_dir)) for t in (10.0, 15.0, 20.0) for s in range(5)]

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(args.workers, 5),
        initializer=_init_worker,
        initargs=(str(_REPO),),
    ) as ex:
        list(ex.map(_run_one, tasks))

    thresh_vals = [5.0, 10.0, 15.0, 20.0]
    ref = _load_csv(_REF / "canonical_seed_0.csv")
    js = ref["j"]
    splits = [
        ("All (j=29..900)", np.ones(len(js), dtype=bool)),
        ("Dev (j=29..449)", (js >= 29) & (js <= 449)),
        ("Held-Out (j=480..900)", (js >= 480) & (js <= 900)),
    ]

    rng = np.random.default_rng(BOOT_SEED)
    bidx_by_split = {sp_name: _block_boot_idx(int(np.sum(mask)), BLOCK_LEN, N_BOOT, rng) for sp_name, mask in splits}

    rows: list[dict[str, Any]] = []
    for t in thresh_vals:
        seeds_d = [
            _load_csv(_REF / f"canonical_seed_{s}.csv" if t == 5.0 else raw_dir / f"c1_thresh{int(t)}_seed{s}.csv")
            for s in range(5)
        ]
        for sp_name, mask in splits:
            acc20s, med_errs, mean_inls, acc_fracs = [], [], [], []
            inl_aucs, inl_p02s, inl_p03s = [], [], []
            s_aucs, s_p02s = [], []
            for d in seeds_d:
                err = d["error_m"][mask]
                s_arr = d["s"][mask]
                inl = d["n_inliers"][mask]
                fin = np.isfinite(s_arr)
                acc20s.append(float(np.mean(err <= LOC_THRESH_M)))
                med_errs.append(float(np.median(err)))
                mean_inls.append(float(np.mean(inl)))
                acc_fracs.append(float(np.mean(fin)))

                ip, ir = _pr_curve_general(err, fin, inl.astype(np.float64))
                inl_aucs.append(_auc(ir, ip))
                lv = precision_at_recall(ip, ir, [0.2, 0.3])
                inl_p02s.append(float(lv[0]))
                inl_p03s.append(float(lv[1]))

                sp_c, sr_c = _pr_curve_general(err, fin, -s_arr)
                s_aucs.append(_auc(sr_c, sp_c))
                s_p02s.append(float(precision_at_recall(sp_c, sr_c, [0.2])[0]))

            bidx = bidx_by_split[sp_name]
            ok_mat = np.stack([(d["error_m"][mask] <= LOC_THRESH_M).astype(np.float64) for d in seeds_d], axis=0)
            b_acc = np.empty(N_BOOT, dtype=np.float64)
            b_auc = np.empty(N_BOOT, dtype=np.float64)
            for b in range(N_BOOT):
                ix = bidx[b]
                b_acc[b] = float(np.mean(ok_mat[:, ix]))
                aucs_b = []
                for d in seeds_d:
                    err_s = d["error_m"][mask][ix]
                    s_s = d["s"][mask][ix]
                    inl_s = d["n_inliers"][mask][ix]
                    ip_b, ir_b = _pr_curve_general(err_s, np.isfinite(s_s), inl_s.astype(np.float64))
                    aucs_b.append(_auc(ir_b, ip_b))
                b_auc[b] = float(np.nanmean(aucs_b))

            rows.append(
                {
                    "inlier_thresh_m": int(t),
                    "split": sp_name,
                    "n_queries": int(np.sum(mask)),
                    "accepted_frac_mean": float(np.mean(acc_fracs)),
                    "mean_n_inliers": float(np.mean(mean_inls)),
                    "acc20_mean": float(np.mean(acc20s)),
                    "acc20_std": float(np.std(acc20s, ddof=1)),
                    "acc20_ci95_lo": float(np.nanpercentile(b_acc, 2.5)),
                    "acc20_ci95_hi": float(np.nanpercentile(b_acc, 97.5)),
                    "median_error_m_mean": float(np.mean(med_errs)),
                    "inlier_pr_auc_mean": float(np.mean(inl_aucs)),
                    "inlier_pr_auc_std": float(np.std(inl_aucs, ddof=1)),
                    "inlier_pr_auc_ci95_lo": float(np.nanpercentile(b_auc, 2.5)),
                    "inlier_pr_auc_ci95_hi": float(np.nanpercentile(b_auc, 97.5)),
                    "inlier_p_at_r02_mean": float(np.mean(inl_p02s)),
                    "inlier_p_at_r03_mean": float(np.mean(inl_p03s)),
                    "s_pr_auc_mean": float(np.mean(s_aucs)),
                    "s_p_at_r02_mean": float(np.mean(s_p02s)),
                }
            )

    csv_path = _TABLES / "c1_inlier_thresh_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Plot Acc@20m and n_inliers PR AUC vs inlier_thresh_m (All, Dev, Held-Out)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    colors = {"All (j=29..900)": "#1f77b4", "Dev (j=29..449)": "#ff7f0e", "Held-Out (j=480..900)": "#2ca02c"}
    for sp_name, col in colors.items():
        sub = [r for r in rows if r["split"] == sp_name]
        xs = [r["inlier_thresh_m"] for r in sub]
        ys = [100.0 * r["acc20_mean"] for r in sub]
        yerr_lo = [100.0 * (r["acc20_mean"] - r["acc20_ci95_lo"]) for r in sub]
        yerr_hi = [100.0 * (r["acc20_ci95_hi"] - r["acc20_mean"]) for r in sub]
        ax1.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], marker="o", capsize=4, label=sp_name, color=col)

        ys2 = [r["inlier_pr_auc_mean"] for r in sub]
        y2_lo = [r["inlier_pr_auc_mean"] - r["inlier_pr_auc_ci95_lo"] for r in sub]
        y2_hi = [r["inlier_pr_auc_ci95_hi"] - r["inlier_pr_auc_mean"] for r in sub]
        ax2.errorbar(xs, ys2, yerr=[y2_lo, y2_hi], marker="s", capsize=4, label=sp_name, color=col)

    ax1.set_xlabel("inlier_thresh_m (m)")
    ax1.set_ylabel("Unfiltered Acc@20m (%)")
    ax1.set_title("C1: Acc@20m vs. RANSAC Inlier Threshold")
    ax1.set_xticks(thresh_vals)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("inlier_thresh_m (m)")
    ax2.set_ylabel("PR AUC (n_inliers >= tau)")
    ax2.set_title("C1: Confidence PR AUC vs. RANSAC Inlier Threshold")
    ax2.set_xticks(thresh_vals)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    png_path = _CACHE / "c1_inlier_thresh.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png_path), dpi=150)
    plt.close(fig)

    md = [
        "# Task C1: Sensitivity to `backend.inlier_thresh_m` (`{5, 10, 15, 20}` m)",
        "",
        "- **Runtime override**: `backend.inlier_thresh_m` varied across `{5, 10, 15, 20}` m (`configs/default.yaml` untouched; `5 m` matches canonical `baseline-v1`).",
        "",
        "| `inlier_thresh_m` | Split | Mean `n_inliers` | `Acc@20m` (mean ± std) | 95% Block-Boot CI | `n_inliers` PR AUC | P@R=0.20 | `-s` PR AUC |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['inlier_thresh_m']} | {r['split']} | {r['mean_n_inliers']:.1f} | "
            f"{r['acc20_mean']*100:.2f}% ± {r['acc20_std']*100:.2f}% | "
            f"[{r['acc20_ci95_lo']*100:.2f}%, {r['acc20_ci95_hi']*100:.2f}%] | "
            f"{r['inlier_pr_auc_mean']:.4f} | {r['inlier_p_at_r02_mean']*100:.2f}% | {r['s_pr_auc_mean']:.4f} |"
        )
    md.append("")
    md_path = _CACHE / "c1_inlier_thresh.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Saved {csv_path}, {png_path}, and {md_path}")


if __name__ == "__main__":
    main()
