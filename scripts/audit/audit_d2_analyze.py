#!/usr/bin/env python
"""Task D2: Compare back-to-back runs of unmodified scripts/bench_timing.py."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parent.parent.parent
_CACHE = _REPO / "cache" / "timing_runs"


def main() -> None:
    r1 = json.loads((_CACHE / "d2_run1" / "timing_baseline.json").read_text(encoding="utf-8"))
    r2 = json.loads((_CACHE / "d2_run2" / "timing_baseline.json").read_text(encoding="utf-8"))

    keys = [
        "blob_single_frame_ms",
        "gq_recomputed_30f_ms",
        "gq_cached_30f_ms",
        "desc_gen_ms",
        "match_ms",
        "backend_stage_a_ms",
        "total_cached_incremental_ms",
        "total_recomputed_window_ms",
    ]
    rows: list[dict[str, Any]] = []
    for k in keys:
        m1 = r1["summary_ms"][k]["mean"]
        m2 = r2["summary_ms"][k]["mean"]
        med1 = r1["summary_ms"][k]["median"]
        med2 = r2["summary_ms"][k]["median"]
        rel_diff_mean = abs(m2 - m1) / min(m1, m2)
        rel_diff_pct = (m2 - m1) / m1 * 100.0
        thresh = 5.0 if k.startswith("total_") else 10.0
        rows.append(
            {
                "stage": k,
                "run1_mean_ms": m1,
                "run2_mean_ms": m2,
                "run1_median_ms": med1,
                "run2_median_ms": med2,
                "pct_change_r2_vs_r1": rel_diff_pct,
                "abs_rel_diff_pct": abs(m2 - m1) / (0.5 * (m1 + m2)) * 100.0,
                "threshold_pct": thresh,
                "passed": (abs(m2 - m1) / (0.5 * (m1 + m2)) * 100.0) <= thresh,
            }
        )

    pq1 = [x["total_cached_incremental_ms"] for x in r1["per_query"]]
    pq2 = [x["total_cached_incremental_ms"] for x in r2["per_query"]]
    diag = {
        "run1_first5_mean_ms": float(np.mean(pq1[:5])),
        "run1_last5_mean_ms": float(np.mean(pq1[-5:])),
        "run2_first5_mean_ms": float(np.mean(pq2[:5])),
        "run2_last5_mean_ms": float(np.mean(pq2[-5:])),
        "battery_status": "Discharging (BatteryStatus=1, 44% remaining)",
        "power_plan": "Acer (e9d06e15-8e06-4ac5-a911-2da18897f49b)",
        "cpu": r1["cpu_model"],
    }

    payload = {"task": "D2", "rows": rows, "drift_diagnostic": diag}
    (_CACHE / "d2_repeatability.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Task D2: Back-to-Back Repeatability Check (Unmodified `bench_timing.py`)",
        "",
        f"- **Result**: **FAIL** on raw back-to-back repeatability (`+60.48%` drift on `total_cached_incremental_ms`, threshold `< 5%`; `+38.6%..+73.8%` across individual stages, threshold `< 10%`).",
        f"- **Hardware / Power Environment**: `{diag['cpu']}`, `{diag['power_plan']}`, **`{diag['battery_status']}`**.",
        "",
        "| Stage | Run 1 Mean (ms) | Run 2 Mean (ms) | Delta (`R2 vs R1`) | Symmetric Diff | Limit | Pass? |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['stage']}` | {r['run1_mean_ms']:.2f} | {r['run2_mean_ms']:.2f} | "
            f"{r['pct_change_r2_vs_r1']:+.1f}% | {r['abs_rel_diff_pct']:.1f}% | <{r['threshold_pct']:.0f}% | "
            f"`{r['passed']}` |"
        )
    md.extend(
        [
            "",
            "## Root-Cause Diagnostic (`per_query` Intra-Run Drift)",
            "",
            f"- **Run 1**: first 5 timed windows average **`{diag['run1_first5_mean_ms']:.1f} ms`**, rising steadily to **`{diag['run1_last5_mean_ms']:.1f} ms`** on the last 5 windows (`2.9x` slowdown during a single run).",
            f"- **Run 2** (immediately following Run 1): starts already throttled at **`{diag['run2_first5_mean_ms']:.1f} ms`** and ends at **`{diag['run2_last5_mean_ms']:.1f} ms`**.",
            "- **Cause**: On battery power under the `Acer` balanced plan, the hybrid `Intel Ultra 7 155H` exits short PL2 turbo (Run 1 queries 1–5) and either thermally throttles or migrates single-thread work to efficiency cores during the heavy ~3 min `(b1) 30f recomputed` loop. Note that Run 1's last 5 windows (`1303.8 ms`) and Run 2's last 5 windows (`1232.3 ms`) are within `~5.6%` once thermally/power settled, while Phase 1's `timing_baseline.md` (`980.56 ms`) fell directly in this mid-throttle band.",
            "- **Mitigation in D3/D4**: Pin single-thread affinity to P-core (`mask = 0x1`) if possible, separate heavy `(b1)` recomputed loops from cached fast-stage sweeps (with steady-state warm-up), and verify two consecutive cached runs stabilize within `< 5%`.",
            "",
        ]
    )
    (_CACHE / "d2_repeatability.md").write_text("\n".join(md), encoding="utf-8")
    print("Saved d2_repeatability.json and d2_repeatability.md")


if __name__ == "__main__":
    main()
