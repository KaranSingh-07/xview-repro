#!/usr/bin/env python
"""Read-only metrics audit over reports/full_seed_*.csv.

Reads ONLY reports/full_seed_*.csv (does not rerun any pipeline or ablations)
and writes audit/05_metrics.md plus diagnostic PNG figures into audit/.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LOC_THRESH_M = 20.0
DIST_GRID_M = [2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]
RECALL_LEVELS = [0.2, 0.3, 0.4, 0.5]
QUANTILES_PCT = [10, 25, 50, 75, 90]
BOOTSTRAP_BLOCK_LEN = 30
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 2026


def load_seed_csvs(reports_dir: Path) -> tuple[list[str], dict[int, dict[str, np.ndarray]]]:
    """Load all reports/full_seed_*.csv files and record exact column names."""
    csv_paths = sorted(reports_dir.glob("full_seed_*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No full_seed_*.csv files found in {reports_dir}")

    columns: list[str] | None = None
    data: dict[int, dict[str, np.ndarray]] = {}

    for p in csv_paths:
        seed_str = p.stem.rsplit("_", 1)[-1]
        seed = int(seed_str)
        with open(p, "r", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"Missing header in {p}")
            if columns is None:
                columns = list(reader.fieldnames)
            elif list(reader.fieldnames) != columns:
                raise ValueError(f"Column mismatch in {p}: {reader.fieldnames} vs {columns}")
            rows = list(reader)

        data[seed] = {
            "j": np.array([int(r["j"]) for r in rows], dtype=np.int64),
            "error_m": np.array([float(r["error_m"]) for r in rows], dtype=np.float64),
            "s": np.array([float(r["s"]) for r in rows], dtype=np.float64),
            "n_inliers": np.array([int(r["n_inliers"]) for r in rows], dtype=np.int64),
            "n_q_vertices": np.array([int(r["n_q_vertices"]) for r in rows], dtype=np.int64),
            "n_matches": np.array([int(r["n_matches"]) for r in rows], dtype=np.int64),
        }

    assert columns is not None
    return columns, data


def compute_pr_curve_audit(
    errors: np.ndarray,
    s: np.ndarray,
    scores: np.ndarray,
    higher_is_better: bool,
    t_L: float = LOC_THRESH_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[float, float], float]:
    """Compute PR curve with recall = TP / (TP + FN) where positive means error <= t_L.

    Acceptance rule:
      * finite `s` (valid localization output with >= 3 inliers) AND `np.isfinite(scores)`
      * `scores >= tau` if `higher_is_better` else `scores <= tau`

    Thresholds are swept across all unique valid finite score values in strict->loose order
    so recall rises monotonically from 0 toward max achieved recall.
    """
    pos = errors <= t_L
    p_total = int(pos.sum())
    finite_valid = np.isfinite(s) & np.isfinite(scores)
    valid_vals = np.unique(scores[finite_valid])

    if higher_is_better:
        thresholds = np.sort(valid_vals)[::-1]
    else:
        thresholds = np.sort(valid_vals)

    precs = []
    recs = []
    used_taus = []
    for tau in thresholds:
        if higher_is_better:
            acc = finite_valid & (scores >= tau)
        else:
            acc = finite_valid & (scores <= tau)
        n_acc = int(acc.sum())
        tp = int((acc & pos).sum())
        prec = (tp / float(n_acc)) if n_acc > 0 else 1.0
        rec = (tp / float(p_total)) if p_total > 0 else 0.0
        precs.append(prec)
        recs.append(rec)
        used_taus.append(float(tau))

    prec_arr = np.asarray(precs, dtype=np.float64)
    rec_arr = np.asarray(recs, dtype=np.float64)
    tau_arr = np.asarray(used_taus, dtype=np.float64)

    p_at_r: dict[float, float] = {}
    for lvl in RECALL_LEVELS:
        m = rec_arr >= lvl
        p_at_r[lvl] = float(np.max(prec_arr[m])) if np.any(m) else float("nan")

    # PR AUC: prepend (0.0, prec_arr[0]) if recall starts > 0, integrate with trapezoid rule
    if len(rec_arr) == 0:
        auc = 0.0
    else:
        if rec_arr[0] > 0.0:
            r_int = np.concatenate([[0.0], rec_arr])
            p_int = np.concatenate([[prec_arr[0]], prec_arr])
        else:
            r_int = rec_arr
            p_int = prec_arr
        auc = float(np.trapezoid(p_int, r_int))

    return prec_arr, rec_arr, tau_arr, p_at_r, auc


def moving_block_bootstrap_ci(
    indicator: np.ndarray,
    block_len: int,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Circular moving-block bootstrap 95% CI for mean(indicator)."""
    n = len(indicator)
    n_blocks = int(np.ceil(n / float(block_len)))
    starts = rng.integers(0, n, size=(n_resamples, n_blocks))
    offsets = np.arange(block_len, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n  # (B, n_blocks, block_len)
    flat_idx = idx.reshape(n_resamples, n_blocks * block_len)[:, :n]
    means = indicator[flat_idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(indicator.mean()), float(lo), float(hi)


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    reports_dir = repo / "reports"
    audit_dir = repo / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    columns, data = load_seed_csvs(reports_dir)
    seeds = sorted(data.keys())

    # Check column availability explicitly
    has_inlier_fraction_col = "inlier_fraction" in columns
    has_s_col = "s" in columns
    has_n_inliers_col = "n_inliers" in columns
    has_n_matches_col = "n_matches" in columns

    md: list[str] = []
    md.append("# Step 5 — Independent Metrics Audit (`reports/full_seed_*.csv`)\n")
    md.append("Generated by `audit/audit_metrics.py` reading **only** `reports/full_seed_*.csv`.\n")

    md.append("## Exact CSV Columns Present\n")
    md.append(f"- Files read: {', '.join(f'`reports/full_seed_{s}.csv`' for s in seeds)} ({len(data[seeds[0]]['j'])} rows per seed; `j` = {int(data[seeds[0]]['j'][0])}..{int(data[seeds[0]]['j'][-1])})\n")
    md.append(f"- Exact header columns (`{len(columns)}`): `{', '.join(columns)}`\n")
    md.append(
        f"- Column availability for Step 5(2): `s` present={has_s_col}; `n_inliers` present={has_n_inliers_col}; "
        f"standalone `inlier_fraction` column present={has_inlier_fraction_col} (`n_matches` present={has_n_matches_col}, "
        "so `inlier_fraction = n_inliers / n_matches` is derived cleanly with `0` where `n_matches == 0`).\n"
    )

    # ------------------------------------------------------------------
    # 1. Acc@20m per seed and mean +/- std
    # ------------------------------------------------------------------
    md.append("\n## 1. Acc@20m Per Seed and Mean ± Std Across Seeds\n")
    md.append(
        "- **All-query Acc@20m**: fraction of ALL `N` query windows with `error_m <= 20.0` m.\n"
        "- **Accepted-only Acc@20m**: fraction of ACCEPTED queries (`np.isfinite(s)`) with `error_m <= 20.0` m.\n"
        "- **Unconditional Succ@20m**: `count(isfinite(s) & (error_m <= 20.0)) / N` (reported for cross-check).\n"
    )
    md.append("\n| Seed | N | Accepted (`isfinite(s)`) | Positives (`error<=20m`) | Acc@20m (All) | Acc@20m (Accepted) | Uncond Succ@20m |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|\n")

    acc_all_list, acc_acc_list, succ20_list = [], [], []
    for seed in seeds:
        d = data[seed]
        err = d["error_m"]
        acc_mask = np.isfinite(d["s"])
        pos = err <= LOC_THRESH_M
        acc_all = float(np.mean(pos))
        acc_accepted = float(np.mean(pos[acc_mask]))
        uncond_succ = float(np.mean(acc_mask & pos))
        acc_all_list.append(acc_all)
        acc_acc_list.append(acc_accepted)
        succ20_list.append(uncond_succ)
        md.append(
            f"| {seed} | {len(err)} | {int(acc_mask.sum())} ({100*acc_mask.mean():.2f}%) | "
            f"{int(pos.sum())} | {100*acc_all:.2f}% | {100*acc_accepted:.2f}% | {100*uncond_succ:.2f}% |\n"
        )

    md.append(
        f"| **Mean ± Std (ddof=0)** | {len(data[seeds[0]]['j'])} | "
        f"{np.mean([np.isfinite(data[s]['s']).sum() for s in seeds]):.1f} | "
        f"{np.mean([(data[s]['error_m'] <= LOC_THRESH_M).sum() for s in seeds]):.1f} | "
        f"**{100*np.mean(acc_all_list):.2f}% ± {100*np.std(acc_all_list):.2f}%** | "
        f"**{100*np.mean(acc_acc_list):.2f}% ± {100*np.std(acc_acc_list):.2f}%** | "
        f"**{100*np.mean(succ20_list):.2f}% ± {100*np.std(succ20_list):.2f}%** |\n"
    )

    # ------------------------------------------------------------------
    # 2. PR curves with recall = TP / (TP + FN), positive = error <= 20 m
    # ------------------------------------------------------------------
    md.append("\n## 2. Precision-Recall Curves (`recall = TP / (TP + FN)`, Positive = `error_m <= 20 m`)\n")
    md.append(
        "Note: Unlike `src/xview/metrics.py` (`TP / N`), here `TP + FN = count(error_m <= 20.0)` per Step 5(2). "
        "Acceptance requires `np.isfinite(s)` plus the swept criterion (`s <= t_c`, `n_inliers >= tau`, or `inlier_fraction >= tau`).\n"
    )

    metric_specs = [
        ("s (<= t_c)", False, lambda d: d["s"]),
        ("n_inliers (>= tau)", True, lambda d: d["n_inliers"].astype(np.float64)),
        (
            "inlier_fraction (n_inliers/n_matches >= tau)",
            True,
            lambda d: np.where(d["n_matches"] > 0, d["n_inliers"] / np.maximum(d["n_matches"], 1), 0.0),
        ),
    ]

    md.append("\n### Per-Seed Mean ± Std and Pooled PR Summary\n")
    md.append("| Score Metric | Mode | P@R=0.2 | P@R=0.3 | P@R=0.4 | P@R=0.5 | Max Recall | PR AUC |\n")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|\n")

    # Also store common-grid curves for plotting
    rec_common = np.linspace(0.0, 1.0, 201)
    fig_pr, ax_pr = plt.subplots(figsize=(7.0, 5.2))
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    for idx_m, (m_name, higher_better, getter) in enumerate(metric_specs):
        p_r_seeds = {r: [] for r in RECALL_LEVELS}
        auc_seeds = []
        max_rec_seeds = []
        interp_prec_seeds = []

        for seed in seeds:
            d = data[seed]
            scores = getter(d)
            prec_c, rec_c, _, p_at_r, auc = compute_pr_curve_audit(d["error_m"], d["s"], scores, higher_better)
            for r in RECALL_LEVELS:
                p_r_seeds[r].append(p_at_r[r])
            auc_seeds.append(auc)
            max_rec_seeds.append(float(rec_c[-1]) if len(rec_c) else 0.0)

            # Precision envelope on common recall grid up to max_rec
            env = np.full(len(rec_common), np.nan, dtype=np.float64)
            for k, rt in enumerate(rec_common):
                mask = rec_c >= rt
                if np.any(mask):
                    env[k] = float(np.max(prec_c[mask]))
            interp_prec_seeds.append(env)

        def _fmt_pr(vals: list[float]) -> str:
            arr = np.asarray(vals, dtype=np.float64)
            if np.all(np.isnan(arr)):
                return "n/a"
            if np.any(np.isnan(arr)):
                return f"{100*np.nanmean(arr):.2f}% ± {100*np.nanstd(arr):.2f}% (partial)"
            return f"{100*np.mean(arr):.2f}% ± {100*np.std(arr):.2f}%"

        md.append(
            f"| {m_name} | 5-seed mean±std | "
            + " | ".join(_fmt_pr(p_r_seeds[r]) for r in RECALL_LEVELS)
            + f" | {100*np.mean(max_rec_seeds):.2f}% | {np.mean(auc_seeds):.4f} ± {np.std(auc_seeds):.4f} |\n"
        )

        # Pooled across all 5 seeds
        all_err = np.concatenate([data[s]["error_m"] for s in seeds])
        all_s = np.concatenate([data[s]["s"] for s in seeds])
        all_sc = np.concatenate([getter(data[s]) for s in seeds])
        _, rec_p, _, p_at_r_p, auc_p = compute_pr_curve_audit(all_err, all_s, all_sc, higher_better)

        def _fmt_one(v: float) -> str:
            return "n/a" if not np.isfinite(v) else f"{100*v:.2f}%"

        md.append(
            f"| {m_name} | Pooled (4,360 rows) | "
            + " | ".join(_fmt_one(p_at_r_p[r]) for r in RECALL_LEVELS)
            + f" | {100*float(rec_p[-1]):.2f}% | {auc_p:.4f} |\n"
        )

        # Plot envelope where all 5 seeds achieved recall
        env_mat = np.vstack(interp_prec_seeds)  # (5, 201)
        valid_r = np.all(np.isfinite(env_mat), axis=0)
        mean_env = np.mean(env_mat[:, valid_r], axis=0)
        std_env = np.std(env_mat[:, valid_r], axis=0)
        r_plot = rec_common[valid_r]
        c = colors[idx_m]
        ax_pr.plot(r_plot, mean_env, color=c, linewidth=2.0, label=f"{m_name} (AUC={np.mean(auc_seeds):.3f})")
        ax_pr.fill_between(r_plot, np.clip(mean_env - std_env, 0.0, 1.0), np.clip(mean_env + std_env, 0.0, 1.0), color=c, alpha=0.16)

    ax_pr.set_xlabel("Recall = TP / (TP + FN), Positive: error <= 20 m")
    ax_pr.set_ylabel("Precision = TP / |Accepted|")
    ax_pr.set_title("X-View Stage A PR Envelope (5-Seed Mean ± Std)")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.03)
    ax_pr.grid(True, linestyle=":", alpha=0.5)
    ax_pr.legend(loc="best", fontsize=8.5)
    fig_pr.tight_layout()
    fig_pr.savefig(str(audit_dir / "pr_curves.png"), dpi=150)
    plt.close(fig_pr)

    # ------------------------------------------------------------------
    # 3. Success-vs-distance curve at recall approx 0.3 operating point
    # ------------------------------------------------------------------
    md.append("\n## 3. Success-vs-Distance Curve at `recall ≈ 0.3` Operating Point (`s <= t_c`)\n")
    md.append(
        "For each seed, we select threshold `t_c` on `s` minimizing `|recall - 0.3|` (with `recall = TP / (TP + FN)`). "
        "Reported rate is `mean(error_m[accepted] <= d)` among accepted queries at that operating point "
        "(followed by unconditional `mean(accepted & (error_m <= d))` over all `N` queries for reference).\n"
    )
    md.append("\n| Seed | Chosen `t_c` (m) | Achieved Recall | Accepted `n_acc` | Precision | Acc-Succ@20m | Uncond-Succ@20m |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|\n")

    cond_succ_mat = []
    uncond_succ_mat = []
    for seed in seeds:
        d = data[seed]
        err = d["error_m"]
        s_vals = d["s"]
        pos = err <= LOC_THRESH_M
        p_total = int(pos.sum())

        prec_c, rec_c, tau_c, _, _ = compute_pr_curve_audit(err, s_vals, s_vals, higher_is_better=False)
        best_idx = int(np.argmin(np.abs(rec_c - 0.3)))
        tc_star = float(tau_c[best_idx])
        rec_star = float(rec_c[best_idx])
        prec_star = float(prec_c[best_idx])

        acc_op = np.isfinite(s_vals) & (s_vals <= tc_star)
        cond_curve = [float(np.mean(err[acc_op] <= thr)) for thr in DIST_GRID_M]
        uncond_curve = [float(np.mean(acc_op & (err <= thr))) for thr in DIST_GRID_M]
        cond_succ_mat.append(cond_curve)
        uncond_succ_mat.append(uncond_curve)

        idx20 = DIST_GRID_M.index(20.0)
        md.append(
            f"| {seed} | {tc_star:.4f} | {100*rec_star:.2f}% ({int((acc_op & pos).sum())}/{p_total}) | "
            f"{int(acc_op.sum())} | {100*prec_star:.2f}% | {100*cond_curve[idx20]:.2f}% | {100*uncond_curve[idx20]:.2f}% |\n"
        )

    cond_arr = np.asarray(cond_succ_mat, dtype=np.float64)
    uncond_arr = np.asarray(uncond_succ_mat, dtype=np.float64)

    md.append("\n### Success vs. Distance Across Thresholds `d` (5-Seed Mean ± Std at `recall ≈ 0.3`)\n")
    md.append("| `d` (m) | Accepted-Only Success (`<= d | accepted`) | Unconditional Success (`accepted & <= d` / `N`) |\n")
    md.append("|---:|---:|---:|\n")
    for k, thr in enumerate(DIST_GRID_M):
        md.append(
            f"| {thr:.0f} | {100*cond_arr[:, k].mean():.2f}% ± {100*cond_arr[:, k].std():.2f}% | "
            f"{100*uncond_arr[:, k].mean():.2f}% ± {100*uncond_arr[:, k].std():.2f}% |\n"
        )

    fig_s, ax_s = plt.subplots(figsize=(6.8, 4.8))
    cm, cs = 100.0 * cond_arr.mean(axis=0), 100.0 * cond_arr.std(axis=0)
    um, us = 100.0 * uncond_arr.mean(axis=0), 100.0 * uncond_arr.std(axis=0)
    ax_s.plot(DIST_GRID_M, cm, marker="o", color="#1f77b4", linewidth=2.0, label="Accepted queries (`error <= d | accepted`)")
    ax_s.fill_between(DIST_GRID_M, np.clip(cm - cs, 0.0, 100.0), np.clip(cm + cs, 0.0, 100.0), color="#1f77b4", alpha=0.18)
    ax_s.plot(DIST_GRID_M, um, marker="s", color="#2ca02c", linewidth=1.8, linestyle="--", label="All queries (`accepted & error <= d`)")
    ax_s.fill_between(DIST_GRID_M, np.clip(um - us, 0.0, 100.0), np.clip(um + us, 0.0, 100.0), color="#2ca02c", alpha=0.14)
    ax_s.axvline(20.0, color="#d62728", linestyle=":", linewidth=1.3, label="t_L = 20 m")
    ax_s.set_xlabel("Distance Threshold d (m)")
    ax_s.set_ylabel("Success Rate (%)")
    ax_s.set_title("Success vs Distance at Operating Point (recall ≈ 0.3)")
    ax_s.set_ylim(0.0, 102.0)
    ax_s.grid(True, linestyle=":", alpha=0.5)
    ax_s.legend(loc="best", fontsize=8.5)
    fig_s.tight_layout()
    fig_s.savefig(str(audit_dir / "success_at_recall03.png"), dpi=150)
    plt.close(fig_s)

    # ------------------------------------------------------------------
    # 4. Quantiles (10, 25, 50, 75, 90%) of error_m per seed and pooled
    # ------------------------------------------------------------------
    md.append("\n## 4. `error_m` Quantiles (10%, 25%, 50%, 75%, 90%)\n")
    md.append("| Scope | Q10 (m) | Q25 (m) | Q50 Median (m) | Q75 (m) | Q90 (m) |\n")
    md.append("|---|---:|---:|---:|---:|---:|\n")

    for seed in seeds:
        qs = np.percentile(data[seed]["error_m"], QUANTILES_PCT)
        md.append(f"| Seed {seed} (all {len(data[seed]['error_m'])}) | " + " | ".join(f"{q:.2f}" for q in qs) + " |\n")

    pooled_err = np.concatenate([data[s]["error_m"] for s in seeds])
    qs_pool = np.percentile(pooled_err, QUANTILES_PCT)
    md.append(f"| **Pooled (all {len(pooled_err)})** | " + " | ".join(f"**{q:.2f}**" for q in qs_pool) + " |\n")

    pooled_acc_err = np.concatenate([data[s]["error_m"][np.isfinite(data[s]["s"])] for s in seeds])
    qs_pool_acc = np.percentile(pooled_acc_err, QUANTILES_PCT)
    md.append(f"| Pooled accepted (`isfinite(s)`, {len(pooled_acc_err)}) | " + " | ".join(f"{q:.2f}" for q in qs_pool_acc) + " |\n")

    # ------------------------------------------------------------------
    # 5. Temporal slice: even-indexed vs odd-indexed windows
    # ------------------------------------------------------------------
    md.append("\n## 5. Temporal Slice: Even-Indexed vs Odd-Indexed Windows (Acc@20m)\n")
    md.append(
        "Row index `0, 2, 4, ...` corresponds to odd `j` (`29, 31, ...`; 436 windows); "
        "row index `1, 3, 5, ...` corresponds to even `j` (`30, 32, ...`; 436 windows).\n"
    )
    md.append("\n| Seed | Even-idx Acc@20m (All) | Odd-idx Acc@20m (All) | Diff (Even - Odd) | Even-idx Acc@20m (Accepted) | Odd-idx Acc@20m (Accepted) |\n")
    md.append("|---|---:|---:|---:|---:|---:|\n")

    ev_all, od_all, ev_acc, od_acc = [], [], [], []
    for seed in seeds:
        d = data[seed]
        err = d["error_m"]
        acc_mask = np.isfinite(d["s"])
        even = np.arange(len(err)) % 2 == 0
        odd = ~even

        ea = float(np.mean(err[even] <= LOC_THRESH_M))
        oa = float(np.mean(err[odd] <= LOC_THRESH_M))
        eac = float(np.mean(err[even & acc_mask] <= LOC_THRESH_M))
        oac = float(np.mean(err[odd & acc_mask] <= LOC_THRESH_M))
        ev_all.append(ea)
        od_all.append(oa)
        ev_acc.append(eac)
        od_acc.append(oac)
        md.append(
            f"| {seed} | {100*ea:.2f}% | {100*oa:.2f}% | {100*(ea - oa):+.2f} pp | {100*eac:.2f}% | {100*oac:.2f}% |\n"
        )

    md.append(
        f"| **Mean ± Std** | **{100*np.mean(ev_all):.2f}% ± {100*np.std(ev_all):.2f}%** | "
        f"**{100*np.mean(od_all):.2f}% ± {100*np.std(od_all):.2f}%** | "
        f"**{100*(np.mean(ev_all) - np.mean(od_all)):+.2f} pp** | "
        f"{100*np.mean(ev_acc):.2f}% ± {100*np.std(ev_acc):.2f}% | "
        f"{100*np.mean(od_acc):.2f}% ± {100*np.std(od_acc):.2f}% |\n"
    )

    # ------------------------------------------------------------------
    # 6. Block-bootstrap 95% CI for Acc@20m
    # ------------------------------------------------------------------
    md.append("\n## 6. Block-Bootstrap 95% CI for Acc@20m (Block Length = 30, 1,000 Resamples, `default_rng(2026)`)\n")
    md.append("| Scope | Point Est (All Acc@20m) | 95% CI Low | 95% CI High | CI Width (pp) |\n")
    md.append("|---|---:|---:|---:|---:|\n")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    seed_means_mat = []
    for seed in seeds:
        ind = (data[seed]["error_m"] <= LOC_THRESH_M).astype(np.float64)
        seed_means_mat.append(ind)
        est, lo, hi = moving_block_bootstrap_ci(ind, BOOTSTRAP_BLOCK_LEN, BOOTSTRAP_RESAMPLES, rng)
        md.append(f"| Seed {seed} | {100*est:.2f}% | {100*lo:.2f}% | {100*hi:.2f}% | {100*(hi - lo):.2f} |\n")

    # Joint window-synchronized block bootstrap across the 5-seed mean indicator per window j
    per_win_mean_ind = np.mean(np.vstack(seed_means_mat), axis=0)
    est_j, lo_j, hi_j = moving_block_bootstrap_ci(per_win_mean_ind, BOOTSTRAP_BLOCK_LEN, BOOTSTRAP_RESAMPLES, rng)
    md.append(
        f"| **5-Seed Mean (synchronized window blocks)** | **{100*est_j:.2f}%** | **{100*lo_j:.2f}%** | **{100*hi_j:.2f}%** | **{100*(hi_j - lo_j):.2f}** |\n"
    )

    # Error distribution + temporal ECDF plot
    fig_e, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for seed in seeds:
        e_sorted = np.sort(data[seed]["error_m"])
        y = np.arange(1, len(e_sorted) + 1) / float(len(e_sorted))
        ax1.plot(e_sorted, y, linewidth=1.4, label=f"Seed {seed}")
    ax1.axvline(20.0, color="#d62728", linestyle="--", linewidth=1.2, label="20 m threshold")
    ax1.set_xscale("log")
    ax1.set_xlabel("error_m (m, log scale)")
    ax1.set_ylabel("Empirical CDF")
    ax1.set_title("Per-Seed error_m ECDF")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=8)

    x_pos = np.arange(len(seeds))
    w = 0.36
    ax2.bar(x_pos - w / 2, [100 * v for v in ev_all], width=w, label="Even-idx (odd j)")
    ax2.bar(x_pos + w / 2, [100 * v for v in od_all], width=w, label="Odd-idx (even j)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"Seed {s}" for s in seeds])
    ax2.set_ylabel("All-Query Acc@20m (%)")
    ax2.set_title("Even vs Odd Window Acc@20m")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="best", fontsize=8)
    fig_e.tight_layout()
    fig_e.savefig(str(audit_dir / "error_distribution.png"), dpi=150)
    plt.close(fig_e)

    md_path = audit_dir / "05_metrics.md"
    md_path.write_text("".join(md), encoding="utf-8")
    print(f"Wrote {md_path} and 3 PNGs in {audit_dir}")


if __name__ == "__main__":
    main()
