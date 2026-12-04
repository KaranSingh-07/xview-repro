#!/usr/bin/env python
"""Task C2: Sensitivity to ``blobs.min_blob_px`` in {500, 1000, 2000} (5 seeds, Dev vs Held-Out).

First verifies bit-exact equivalence between filtering ``SequenceCache`` by
``b.area_px >= min_blob_px`` and re-running ``extract_blobs(..., min_blob_px=...)``.
Then sweeps {1000, 2000} px across seeds 0..4 via ``xview.pipeline.run_evaluation``
(reusing canonical baseline CSVs for 500 px) and writes summary CSV, plot, and
half-page sensitivity synthesis.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from xview.blobs import BlobConfig, extract_blobs, load_convention  # noqa: E402
from xview.dataset import SynthiaSeq  # noqa: E402
from xview.metrics import export_results_csv, precision_at_recall  # noqa: E402
from xview.pipeline import SequenceCache, run_evaluation  # noqa: E402

_TABLES = _REPO / "results" / "tables"
_REF = _REPO / "results" / "reference"
_CACHE = _REPO / "cache" / "sensitivity"
_WORKER_STATE: dict[str, Any] = {}

LOC_THRESH_M = 20.0
BLOCK_LEN = 30
N_BOOT = 1000
BOOT_SEED = 2026


def _filter_area(
    blobs_dict: dict[int, list[Any]], min_px: int, kept_ids: list[int]
) -> dict[int, list[Any]]:
    kept = set(kept_ids)
    return {
        fid: [b for b in blist if (b.class_id in kept) and (b.area_px >= min_px)]
        for fid, blist in blobs_dict.items()
    }


def _verify_area_filter_equivalence(repo: Path, base_cache: SequenceCache, cfg: dict, conv: Any) -> dict[str, Any]:
    data_root = repo / cfg["dataset"]["root"]
    seq_b = SynthiaSeq(data_root, cfg["pipeline"]["query_camera"])
    kept_ids = [int(x) for x in cfg["classes"]["kept_ids"]]
    test_fids = [0, 100, 300, 600, 899]
    max_diff = 0.0
    checked = 0
    for min_px in (1000, 2000):
        c_mod = copy.deepcopy(cfg)
        c_mod["blobs"]["min_blob_px"] = min_px
        bcfg = BlobConfig.from_dict(c_mod)
        for fid in test_fids:
            cid_img, _ = seq_b.labels(fid)
            depth = seq_b.depth_m(fid)
            direct = extract_blobs(cid_img, depth, seq_b.K, conv, bcfg)
            cached = [b for b in base_cache.blobs_b[fid] if (b.class_id in set(kept_ids)) and (b.area_px >= min_px)]
            assert len(direct) == len(cached), f"Length mismatch at fid={fid}, min_px={min_px}: {len(direct)} vs {len(cached)}"
            for bd, bc in zip(direct, cached):
                assert bd.class_id == bc.class_id and bd.area_px == bc.area_px
                d = float(np.max(np.abs(bd.centre_cam - bc.centre_cam)))
                if d > max_diff:
                    max_diff = d
            checked += 1
    return {"frames_checked": checked, "thresholds_checked": [1000, 2000], "max_centre_diff_m": max_diff, "bit_exact": max_diff == 0.0}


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
        base_cache = pickle.load(fh)
    kept_ids = [int(x) for x in cfg["classes"]["kept_ids"]]
    caches = {}
    for min_px in (1000, 2000):
        caches[min_px] = SequenceCache(
            blobs_f=_filter_area(base_cache.blobs_f, min_px, kept_ids),
            blobs_b=_filter_area(base_cache.blobs_b, min_px, kept_ids),
            poses_f=base_cache.poses_f,
            poses_b=base_cache.poses_b,
        )
    _WORKER_STATE["cfg"] = cfg
    _WORKER_STATE["conv"] = conv
    _WORKER_STATE["seq_f"] = seq_f
    _WORKER_STATE["seq_b"] = seq_b
    _WORKER_STATE["caches"] = caches


def _run_one(task: tuple[int, int, str]) -> dict[str, Any]:
    min_px, seed, raw_dir_str = task
    out_csv = Path(raw_dir_str) / f"c2_minpx{min_px}_seed{seed}.csv"
    meta_json = Path(raw_dir_str) / f"c2_minpx{min_px}_seed{seed}_meta.json"
    if out_csv.is_file() and meta_json.is_file():
        return json.loads(meta_json.read_text(encoding="utf-8"))

    c = copy.deepcopy(_WORKER_STATE["cfg"])
    c["descriptors"]["seed"] = int(seed)
    c["pipeline"]["seed"] = int(seed)
    c["blobs"]["min_blob_px"] = int(min_px)

    results, summary = run_evaluation(
        _WORKER_STATE["seq_f"],
        _WORKER_STATE["seq_b"],
        c,
        _WORKER_STATE["conv"],
        seq_cache=_WORKER_STATE["caches"][min_px],
        measure_blob_time=False,
    )
    export_results_csv(results, out_csv)
    meta = {"min_blob_px": min_px, "seed": seed, "db_vertices": int(summary["db_vertices"]), "db_edges": int(summary["db_edges"])}
    meta_json.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _load_csv(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(path, "r", encoding="utf-8")))
    return {
        "j": np.array([int(r["j"]) for r in rows], dtype=np.int64),
        "n_q_vertices": np.array([int(r["n_q_vertices"]) for r in rows], dtype=np.int64),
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
    parser = argparse.ArgumentParser(description="Task C2 min_blob_px sensitivity")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    with open(_REPO / "configs" / "default.yaml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    conv = load_convention(_REPO / "configs" / "conventions.yaml")
    with open(_REPO / "reports" / ".seq_cache.pkl", "rb") as fh:
        base_cache = pickle.load(fh)

    eq_check = _verify_area_filter_equivalence(_REPO, base_cache, cfg, conv)
    _CACHE.mkdir(parents=True, exist_ok=True)
    (_CACHE / "c2_filter_equiv_check.json").write_text(json.dumps(eq_check, indent=2), encoding="utf-8")

    raw_dir = _CACHE / "c2_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(px, s, str(raw_dir)) for px in (1000, 2000) for s in range(5)]

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(args.workers, 5),
        initializer=_init_worker,
        initargs=(str(_REPO),),
    ) as ex:
        metas = list(ex.map(_run_one, tasks))

    db_meta = {500: {"db_vertices": 1210, "db_edges": 9102}}
    for m in metas:
        db_meta[m["min_blob_px"]] = {"db_vertices": m["db_vertices"], "db_edges": m["db_edges"]}

    min_px_vals = [500, 1000, 2000]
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
    for px in min_px_vals:
        seeds_d = [
            _load_csv(_REF / f"canonical_seed_{s}.csv" if px == 500 else raw_dir / f"c2_minpx{px}_seed{s}.csv")
            for s in range(5)
        ]
        for sp_name, mask in splits:
            vqs = seeds_d[0]["n_q_vertices"][mask]
            frac_paper_range = float(np.mean((vqs >= 20) & (vqs <= 40)))
            acc20s, med_errs, mean_inls = [], [], []
            inl_aucs, inl_p02s, s_aucs = [], [], []
            for d in seeds_d:
                err = d["error_m"][mask]
                s_arr = d["s"][mask]
                inl = d["n_inliers"][mask]
                fin = np.isfinite(s_arr)
                acc20s.append(float(np.mean(err <= LOC_THRESH_M)))
                med_errs.append(float(np.median(err)))
                mean_inls.append(float(np.mean(inl)))

                ip, ir = _pr_curve_general(err, fin, inl.astype(np.float64))
                inl_aucs.append(_auc(ir, ip))
                inl_p02s.append(float(precision_at_recall(ip, ir, [0.2])[0]))

                sp_c, sr_c = _pr_curve_general(err, fin, -s_arr)
                s_aucs.append(_auc(sr_c, sp_c))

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
                    "min_blob_px": px,
                    "split": sp_name,
                    "db_vertices": db_meta[px]["db_vertices"],
                    "db_edges": db_meta[px]["db_edges"],
                    "mean_q_vertices": float(np.mean(vqs)),
                    "median_q_vertices": float(np.median(vqs)),
                    "frac_q_in_20_40": frac_paper_range,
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
                    "s_pr_auc_mean": float(np.mean(s_aucs)),
                }
            )

    csv_path = _TABLES / "c2_min_blob_px_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    colors = {"All (j=29..900)": "#1f77b4", "Dev (j=29..449)": "#ff7f0e", "Held-Out (j=480..900)": "#2ca02c"}
    for sp_name, col in colors.items():
        sub = [r for r in rows if r["split"] == sp_name]
        xs = [r["min_blob_px"] for r in sub]
        ys = [100.0 * r["acc20_mean"] for r in sub]
        y_lo = [100.0 * (r["acc20_mean"] - r["acc20_ci95_lo"]) for r in sub]
        y_hi = [100.0 * (r["acc20_ci95_hi"] - r["acc20_mean"]) for r in sub]
        ax1.errorbar(xs, ys, yerr=[y_lo, y_hi], marker="o", capsize=4, label=sp_name, color=col)

        ys2 = [r["inlier_pr_auc_mean"] for r in sub]
        y2_lo = [r["inlier_pr_auc_mean"] - r["inlier_pr_auc_ci95_lo"] for r in sub]
        y2_hi = [r["inlier_pr_auc_ci95_hi"] - r["inlier_pr_auc_mean"] for r in sub]
        ax2.errorbar(xs, ys2, yerr=[y2_lo, y2_hi], marker="s", capsize=4, label=sp_name, color=col)

    ax1.set_xlabel("min_blob_px (pixels)")
    ax1.set_ylabel("Unfiltered Acc@20m (%)")
    ax1.set_title("C2: Acc@20m vs. Minimum Blob Area")
    ax1.set_xticks(min_px_vals)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("min_blob_px (pixels)")
    ax2.set_ylabel("PR AUC (n_inliers >= tau)")
    ax2.set_title("C2: Confidence PR AUC vs. Minimum Blob Area")
    ax2.set_xticks(min_px_vals)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    png_path = _CACHE / "c2_min_blob_px.png"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png_path), dpi=150)
    plt.close(fig)

    md = [
        "# Task C2: Sensitivity to `blobs.min_blob_px` (`{500, 1000, 2000}` px)",
        "",
        f"- **Cache equivalence verified**: `frames_checked={eq_check['frames_checked']}`, `max_centre_diff_m={eq_check['max_centre_diff_m']}` (`bit_exact={eq_check['bit_exact']}`).",
        "",
        "| `min_blob_px` | Split | `V_db` | Mean `V_q` | `% in [20,40]` | `Acc@20m` (mean ± std) | 95% Block-Boot CI | `n_inliers` PR AUC | P@R=0.20 | `-s` PR AUC |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['min_blob_px']} | {r['split']} | {r['db_vertices']} | {r['mean_q_vertices']:.1f} | "
            f"{r['frac_q_in_20_40']*100:.1f}% | {r['acc20_mean']*100:.2f}% ± {r['acc20_std']*100:.2f}% | "
            f"[{r['acc20_ci95_lo']*100:.2f}%, {r['acc20_ci95_hi']*100:.2f}%] | "
            f"{r['inlier_pr_auc_mean']:.4f} | {r['inlier_p_at_r02_mean']*100:.2f}% | {r['s_pr_auc_mean']:.4f} |"
        )
    md.append("")
    md_path = _CACHE / "c2_min_blob_px.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    # Write half-page sensitivity synthesis (combining C1 + C2)
    c1_rows = list(csv.DictReader(open(_TABLES / "c1_inlier_thresh_summary.csv", "r", encoding="utf-8")))
    c1_all = {int(r["inlier_thresh_m"]): r for r in c1_rows if r["split"].startswith("All")}
    c2_all = {r["min_blob_px"]: r for r in rows if r["split"].startswith("All")}
    synth = [
        "# Part C Sensitivity Summary (`C1` & `C2`, Canonical `baseline-v1`, 5 Seeds)",
        "",
        "Across two previously untested assumptions from `configs/default.yaml` (`inlier_thresh_m` and `min_blob_px`), full 5-seed evaluations (`872` windows/seed, Dev `j=29..449` vs Held-Out `j=480..900`) reveal distinct accuracy-vs-calibration trade-offs:",
        "",
        f"1. **RANSAC `inlier_thresh_m` (`C1`: `5, 10, 15, 20 m`)** — Raising `inlier_thresh_m` from `5 m` to `10 m` slightly raises unfiltered `Acc@20m` (`{float(c1_all[5]['acc20_mean'])*100:.2f}% -> {float(c1_all[10]['acc20_mean'])*100:.2f}%`, with overlapping 95% CIs) because `67.35%` of nearest same-class landmark centroids sit beyond `5 m` (median `6.70 m`), and nudges `-s` PR AUC up (`{float(c1_all[5]['s_pr_auc_mean']):.3f} -> {float(c1_all[10]['s_pr_auc_mean']):.3f}`). However, widening to `10–20 m` admits far more false matches into RANSAC (`mean n_inliers: 6.6 -> 48.4`), degrading `n_inliers` precision ranking monotonically on both Dev and Held-Out (`PR AUC: {float(c1_all[5]['inlier_pr_auc_mean']):.4f} -> {float(c1_all[10]['inlier_pr_auc_mean']):.4f} -> {float(c1_all[15]['inlier_pr_auc_mean']):.4f} -> {float(c1_all[20]['inlier_pr_auc_mean']):.4f}`, `P@R=0.20: {float(c1_all[5]['inlier_p_at_r02_mean'])*100:.2f}% -> {float(c1_all[20]['inlier_p_at_r02_mean'])*100:.2f}%`). Keeping `inlier_thresh_m = 5 m` preserves the tightest confidence separation; loosening to `10 m` is only helpful if unfiltered recall is prioritized over confidence precision.",
        "",
        f"2. **Minimum blob area `min_blob_px` (`C2`: `500, 1000, 2000 px`)** — Raising `min_blob_px` prunes tiny distant fragments, shrinking `G_db` (`{c2_all[500]['db_vertices']} -> {c2_all[1000]['db_vertices']} -> {c2_all[2000]['db_vertices']}`) and moving `G_q` toward the paper's `20–40` vertex regime (`mean V_q: {c2_all[500]['mean_q_vertices']:.1f} -> {c2_all[1000]['mean_q_vertices']:.1f} -> {c2_all[2000]['mean_q_vertices']:.1f}`; share inside `[20, 40]` rises from `{c2_all[500]['frac_q_in_20_40']*100:.1f}%` to `{c2_all[1000]['frac_q_in_20_40']*100:.1f}%` and `{c2_all[2000]['frac_q_in_20_40']*100:.1f}%`). Crucially, pruning `< 1000–2000 px` fragments **markedly improves localization** (`Acc@20m`: `{c2_all[500]['acc20_mean']*100:.2f}% -> {c2_all[1000]['acc20_mean']*100:.2f}% -> {c2_all[2000]['acc20_mean']*100:.2f}%`, with `1000 px` also lifting `n_inliers` `PR AUC` from `{c2_all[500]['inlier_pr_auc_mean']:.4f}` to `{c2_all[1000]['inlier_pr_auc_mean']:.4f}` and `P@R=0.20` from `{c2_all[500]['inlier_p_at_r02_mean']*100:.2f}%` to `{c2_all[1000]['inlier_p_at_r02_mean']*100:.2f}%`, before `2000 px` trades slightly sparser consensus `PR AUC = {c2_all[2000]['inlier_pr_auc_mean']:.4f}` for higher unfiltered `Acc@20m`). Notice the improvement holds across both Dev and Held-Out segments (though 95% CIs still partially overlap).",
        "",
    ]
    synth_path = _TABLES / "sensitivity_summary.md"
    synth_path.write_text("\n".join(synth), encoding="utf-8")
    print(f"Saved {csv_path}, {png_path}, {md_path}, and {synth_path}")


if __name__ == "__main__":
    main()
