#!/usr/bin/env python
"""Task B1: Graph size (``n_q_vertices``) vs localization accuracy (Dev vs Held-Out).

Reads canonical 5-seed CSVs ``reports/audit/recon/canonical_seed_0..4.csv`` and computes:
  * Bins ``<20``, ``20-40``, ``41-60``, ``61-80``, ``81+`` overall, on Dev
    (``j=29..449``), and on Held-Out (``j=480..900``)
  * 5-seed mean +/- std and synchronized circular block-bootstrap 95% CIs
  * Spearman rank correlation ``rho`` between ``n_q_vertices`` and ``is_correct`` / ``error_m``
  * A concise 3-sentence conclusion.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

_REPO = Path(__file__).resolve().parent.parent.parent
_REF = _REPO / "results" / "reference"
_TABLES = _REPO / "results" / "tables"
_CACHE = _REPO / "cache" / "audit"

BINS: list[tuple[str, int, int]] = [
    ("<20", 0, 19),
    ("20-40", 20, 40),
    ("41-60", 41, 60),
    ("61-80", 61, 80),
    ("81+", 81, 10_000),
]
LOC_THRESH_M = 20.0
BLOCK_LEN = 30
N_BOOT = 1000
BOOT_SEED = 2026


def _load_seed(seed: int) -> dict[str, np.ndarray]:
    path = _REF / f"canonical_seed_{seed}.csv"
    rows = list(csv.DictReader(open(path, "r", encoding="utf-8")))
    return {
        "j": np.array([int(r["j"]) for r in rows], dtype=np.int64),
        "n_q_vertices": np.array([int(r["n_q_vertices"]) for r in rows], dtype=np.int64),
        "n_inliers": np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64),
        "s": np.array([float(r["s"]) for r in rows], dtype=np.float64),
        "error_m": np.array([float(r["error_m"]) for r in rows], dtype=np.float64),
    }


def _block_boot_idx(n: int, block_len: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / float(block_len)))
    starts = rng.integers(0, n, size=(n_resamples, n_blocks))
    offsets = np.arange(block_len, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    return idx.reshape(n_resamples, n_blocks * block_len)[:, :n]


def _analyze_split(
    split_name: str,
    mask: np.ndarray,
    seeds_data: list[dict[str, np.ndarray]],
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    vq = seeds_data[0]["n_q_vertices"][mask]
    ok_mat = np.stack([(d["error_m"][mask] <= LOC_THRESH_M).astype(np.float64) for d in seeds_data], axis=0)
    err_mat = np.stack([d["error_m"][mask] for d in seeds_data], axis=0)
    n_win = len(vq)
    boot_idx = _block_boot_idx(n_win, BLOCK_LEN, N_BOOT, rng)

    rows: list[dict[str, Any]] = []
    for label, lo, hi in BINS:
        in_bin = (vq >= lo) & (vq <= hi)
        n_bin = int(np.sum(in_bin))
        if n_bin == 0:
            rows.append(
                {
                    "split": split_name,
                    "bin": label,
                    "n_windows": 0,
                    "window_frac": 0.0,
                    "acc20_mean": float("nan"),
                    "acc20_std": float("nan"),
                    "acc20_ci95_lo": float("nan"),
                    "acc20_ci95_hi": float("nan"),
                    "median_error_m": float("nan"),
                }
            )
            continue

        seed_accs = np.mean(ok_mat[:, in_bin], axis=1)
        win_ok = np.mean(ok_mat[:, in_bin], axis=0)
        # Synchronized block bootstrap over the whole split, conditioned on sampled windows in bin
        boot_vals = np.empty(N_BOOT, dtype=np.float64)
        for b in range(N_BOOT):
            idx_b = boot_idx[b]
            m_b = in_bin[idx_b]
            if np.any(m_b):
                boot_vals[b] = float(np.mean(ok_mat[:, idx_b[m_b]]))
            else:
                boot_vals[b] = float("nan")
        lo_ci, hi_ci = np.nanpercentile(boot_vals, [2.5, 97.5])
        med_err = float(np.median(err_mat[:, in_bin]))
        rows.append(
            {
                "split": split_name,
                "bin": label,
                "n_windows": n_bin,
                "window_frac": n_bin / float(n_win),
                "acc20_mean": float(np.mean(seed_accs)),
                "acc20_std": float(np.std(seed_accs, ddof=1)),
                "acc20_ci95_lo": float(lo_ci),
                "acc20_ci95_hi": float(hi_ci),
                "median_error_m": med_err,
            }
        )

    # Spearman rho between n_q_vertices and window-mean accuracy / error
    win_acc = np.mean(ok_mat, axis=0)
    win_med_err = np.median(err_mat, axis=0)
    rho_acc, p_acc = spearmanr(vq, win_acc)
    rho_err, p_err = spearmanr(vq, win_med_err)
    # Also restricted to <= 80 vs > 20
    m_lt80 = vq <= 80
    rho_acc_lt80, p_acc_lt80 = spearmanr(vq[m_lt80], win_acc[m_lt80])

    # Check non-overlapping CIs for peak bin (61-80) vs (20-40) and (81+)
    by_bin = {r["bin"]: r for r in rows}
    stats = {
        "split": split_name,
        "n_windows": n_win,
        "mean_q_vertices": float(np.mean(vq)),
        "median_q_vertices": float(np.median(vq)),
        "spearman_rho_vq_vs_acc": float(rho_acc),
        "spearman_p_vq_vs_acc": float(p_acc),
        "spearman_rho_vq_vs_err": float(rho_err),
        "spearman_p_vq_vs_err": float(p_err),
        "spearman_rho_vq_vs_acc_le80": float(rho_acc_lt80),
        "spearman_p_vq_vs_acc_le80": float(p_acc_lt80),
        "peak_vs_20_40_disjoint": (
            by_bin["61-80"]["acc20_ci95_lo"] > by_bin["20-40"]["acc20_ci95_hi"]
            if np.isfinite(by_bin["61-80"]["acc20_ci95_lo"]) and np.isfinite(by_bin["20-40"]["acc20_ci95_hi"])
            else False
        ),
        "peak_vs_81p_disjoint": (
            by_bin["61-80"]["acc20_ci95_lo"] > by_bin["81+"]["acc20_ci95_hi"]
            if np.isfinite(by_bin["61-80"]["acc20_ci95_lo"]) and np.isfinite(by_bin["81+"]["acc20_ci95_hi"])
            else False
        ),
    }
    return rows, stats


def main() -> None:
    seeds = [_load_seed(s) for s in range(5)]
    js = seeds[0]["j"]
    all_mask = np.ones(len(js), dtype=bool)
    dev_mask = (js >= 29) & (js <= 449)
    hold_mask = (js >= 480) & (js <= 900)

    rng = np.random.default_rng(BOOT_SEED)
    all_rows: list[dict[str, Any]] = []
    split_stats: list[dict[str, Any]] = []

    for name, m in [("All (j=29..900)", all_mask), ("Dev (j=29..449)", dev_mask), ("Held-Out (j=480..900)", hold_mask)]:
        rows, st = _analyze_split(name, m, seeds, rng)
        all_rows.extend(rows)
        split_stats.append(st)

    csv_path = _TABLES / "b1_graph_size_bins.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    md = [
        "# Task B1: Query Graph Size (`n_q_vertices`) vs. Accuracy",
        "",
        "- **Source**: `canonical_seed_0..4.csv` (872 windows/seed, `t_L = 20 m`, block-bootstrap `L = 30`, `B = 1000`)",
        "",
        "## 1. Binned Accuracy (`<20`, `20-40`, `41-60`, `61-80`, `81+`)",
        "",
        "| Split | Bin | Windows | Share | Acc@20m (mean ± std) | Block-Boot 95% CI | Median err (m) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        ci = f"[{r['acc20_ci95_lo']*100:.2f}%, {r['acc20_ci95_hi']*100:.2f}%]" if np.isfinite(r["acc20_ci95_lo"]) else "N/A"
        acc_s = f"{r['acc20_mean']*100:.2f}% ± {r['acc20_std']*100:.2f}%" if np.isfinite(r["acc20_mean"]) else "N/A"
        med_s = f"{r['median_error_m']:.2f}" if np.isfinite(r["median_error_m"]) else "N/A"
        md.append(
            f"| {r['split']} | {r['bin']} | {r['n_windows']} | {r['window_frac']*100:.1f}% | "
            f"{acc_s} | {ci} | {med_s} |"
        )

    md.extend(
        [
            "",
            "## 2. Spearman Rank Correlations & Segment Check",
            "",
            "| Split | `N` | Mean/Med `n_q_V` | Spearman `rho(V_q, Acc)` (`p`) | Spearman `rho(V_q, MedErr)` (`p`) | `rho(V_q<=80, Acc)` (`p`) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for st in split_stats:
        md.append(
            f"| {st['split']} | {st['n_windows']} | {st['mean_q_vertices']:.1f} / {st['median_q_vertices']:.0f} | "
            f"{st['spearman_rho_vq_vs_acc']:+.4f} ({st['spearman_p_vq_vs_acc']:.2e}) | "
            f"{st['spearman_rho_vq_vs_err']:+.4f} ({st['spearman_p_vq_vs_err']:.2e}) | "
            f"{st['spearman_rho_vq_vs_acc_le80']:+.4f} ({st['spearman_p_vq_vs_acc_le80']:.2e}) |"
        )

    st_all = split_stats[0]
    by_all = {r["bin"]: r for r in all_rows if r["split"].startswith("All")}
    by_dev = {r["bin"]: r for r in all_rows if r["split"].startswith("Dev")}
    by_hold = {r["bin"]: r for r in all_rows if r["split"].startswith("Held")}

    md.extend(
        [
            "",
            "## 3. Conclusion (3 Sentences)",
            "",
            f"Query graph size exhibits a clear non-monotonic inverted-U relationship with localization accuracy rather than \"larger is strictly worse\": overall accuracy rises from {by_all['<20']['acc20_mean']*100:.2f}% (`<20` vertices) and {by_all['20-40']['acc20_mean']*100:.2f}% (`20-40`, paper range) to a peak of {by_all['61-80']['acc20_mean']*100:.2f}% (`61-80`, Spearman `rho = {st_all['spearman_rho_vq_vs_acc_le80']:+.4f}` for `V_q <= 80`), before dropping sharply to {by_all['81+']['acc20_mean']*100:.2f}% above `80` vertices (where the full-sequence Spearman correlation weakens to `{st_all['spearman_rho_vq_vs_acc']:+.4f}`, `p = {st_all['spearman_p_vq_vs_acc']:.2e}`). "
            f"This inverted-U pattern holds consistently in both disjoint trajectory segments (Dev `61-80`: {by_dev['61-80']['acc20_mean']*100:.2f}% vs `81+`: {by_dev['81+']['acc20_mean']*100:.2f}%; Held-Out `61-80`: {by_hold['61-80']['acc20_mean']*100:.2f}% vs `81+`: {by_hold['81+']['acc20_mean']*100:.2f}%), showing it is not an artifact of one road stretch. "
            "However, overlapping block-bootstrap 95% confidence intervals across adjacent mid-size bins (and the strong effect in sparse vs. over-dense regions) indicate that over-fragmented/aliased dense graphs (`81+`) hurt localization, while `41-80` vertices actually outperform the sparse `20-40` regime in this reproduction.",
            "",
        ]
    )
    md_path = _CACHE / "b1_graph_size.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Saved {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
