# X-View Reproduction (`SYNTHIA-SEQS-04-SUMMER`)

Clean-room Python reproduction of **X-View: Graph-Based Semantic Multi-View Localization** (Gawel et al., *IEEE Robotics and Automation Letters*, 2018) evaluated on `SYNTHIA-SEQS-04-SUMMER` (`Omni_F` database vs. `Omni_B` query).

---

## Repository Layout

- `configs/default.yaml` — All tunable parameters (dataset, classes, blobs, graph, descriptors, matching, back-end, evaluation, ablations).
- `configs/conventions.yaml` — Discovered SYNTHIA camera-axis convention (`P = -I_3`, `depth_mode: z`).
- `src/xview/` — Core library (`dataset.py`, `geometry.py`, `blobs.py`, `graph.py`, `descriptors.py`, `matching.py`, `backend.py`, `metrics.py`, `pipeline.py`).
- `scripts/` — Data checks (`check_data.py`, `discover_conventions.py`), visualisations (`viz_graph.py`, `diagnose_matching.py`, `make_figs.py`), evaluation runners (`run_eval.py`, `run_phase5.py`), and audit/verification utilities (`regression_gate.py`, `bench_timing.py`, `profile_stages.py`, `audit_*.py`, `build_phase3_registry.py`, `export_phase3_pdf.py`).
- `tests/` — Unit tests across Phases 1–5 (`pytest`, `40/40` passing).
- `docs/assumptions.md` & `docs/deviations.md` — Tracked open choices (**A1–A17**) and deliberate departures (**D1–D4**).
- `reports/` — Phase 5 baseline CSVs/PNGs (`stage_b_summary.yaml`, historical pre-audit `results_vs_paper.md`), controlled accuracy/timing audit artifacts under `reports/audit/`, and canonical verified outputs under **`reports/final/`** ([XView_Audit_Report.md](reports/final/XView_Audit_Report.md), [XView_Audit_Report.pdf](reports/final/XView_Audit_Report.pdf), `numbers.json`, `CHECKLIST.md`, `logs/`).
- `audit/` — Earlier pre-fix read-only verification bundle (`AUDIT_BUNDLE.md`, `05_metrics.md`, `audit_metrics.py`, diagnostic plots).

---

## Environment Setup

Requires **Python 3.10+** and the following packages:

```bash
pip install numpy scipy opencv-python pyyaml matplotlib pytest
```

Place `SYNTHIA-SEQS-04-SUMMER` under `data/synthia/SYNTHIA-SEQS-04-SUMMER/` (ignored by git).

---

## Running Everything From Scratch

1. **Run all unit tests**:
   ```bash
   python -m pytest -p no:langsmith tests/ -v
   ```
   *(Note: `-p no:langsmith` skips an unrelated global pytest plugin if present.)*

2. **Phase 1 — Data sanity check & camera convention discovery** (~3–5 min):
   ```bash
   python scripts/check_data.py
   python scripts/discover_conventions.py
   ```

3. **Phase 2 — Semantic graph visualisations** (~5–10 min):
   ```bash
   python scripts/viz_graph.py
   ```

4. **Phase 3 — Descriptor & matching diagnostics** (~15 min):
   ```bash
   python scripts/diagnose_matching.py
   ```

5. **Phase 4 — Smoke or single-seed evaluation**:
   ```bash
   python scripts/run_eval.py --max_queries 5 --out reports/smoke_stage_a.csv
   python scripts/run_eval.py --backend stage_a --out reports/eval_stage_a.csv
   ```

6. **Phase 5 — Full 5-seed evaluation, `OMP_NUM_THREADS=1` timing, ablations, sanity review, Stage B comparison, and figures**:
   ```bash
   python -u scripts/run_phase5.py --stage all
   python -u scripts/run_phase5.py --stage stage_b_compare
   python scripts/make_figs.py
   ```

7. **Audit & Optimization Verification (Regression Gate & Single-Thread Benchmark)**:
   ```bash
   python scripts/regression_gate.py
   python scripts/regression_gate.py --eval-5seed
   python scripts/bench_timing.py --pin-cpu 0 --skip-recomputed
   ```

---

## Verified Audit Summary (`audit/phase3` / `main`)

> **Canonical Report**: See [reports/final/XView_Audit_Report.md](reports/final/XView_Audit_Report.md) ([PDF](reports/final/XView_Audit_Report.pdf)) and [reports/final/numbers.json](reports/final/numbers.json). The earlier `reports/results_vs_paper.md` contains superseded pre-fix values and paper misstatements cataloged in [reports/audit/report_corrections.md](reports/audit/report_corrections.md).

### Accuracy (`baseline-v1` parity, 5 seeds x 872 windows, `SYNTHIA-SEQS-04-SUMMER`)
- **Unfiltered `Acc@20m`**: **`22.71% +/- 1.61%`** (median error `59.52 m`).
- **Filtered Confidence (`n_inliers >= tau`, `Recall = TP/(TP+FN)`)**: **`87.21% +/- 4.58%`** precision at nominal `R=0.20` (`24.45%` discrete achieved recall, `6.44%` of queries accepted), `AUROC = 0.799`, **`0.6347`** anchored / **`0.6288`** discrete PR AUC.
- **Unweighted RMS residual (`s <= t_c`)**: **`0.1952`** PR AUC over correct queries (`0.0446` over all queries), `AUROC = 0.451` due to low-inlier RANSAC overfitting (`50.69%` of wrong queries have `n_inliers = 3..5`).

### Single-Thread Runtime (`OMP/MKL/OPENBLAS_NUM_THREADS=1`, Intel Core Ultra 7 155H, `--pin-cpu 0`)
- **`v2` Pinned Baseline (`baseline-v1`)**: **`503.48 ms`** cached Stage A total (`(a) 179.66 ms`, `(b2) 27.59 ms`, `(c) 56.18 ms`, `(d) 108.51 ms`, `(e) 131.52 ms`).
- **Optimized Vectorized (`timing_after.json`, battery power)**: **`98.25 ms`** cached Stage A total (**`5.12x`** speedup vs `v2`: `(a) 50.38 ms`, `(b2) 17.76 ms`, `(c) 11.61 ms`, `(d) 6.58 ms`, `(e) 11.92 ms`).
- **Clean-Run Verification (`reports/final/logs/timing_verify.json`, CPU boost)**: **`65.44 ms`** cached Stage A total (`(a) 29.66 ms`, `(b2) 14.65 ms`, `(c) 8.58 ms`, `(d) 4.71 ms`, `(e) 7.84 ms`) vs **`371.3 +/- 108.5 ms`** in Paper Table I (`arXiv:1709.09905v3`, Xeon E3-1226 C++).
- **Regression Gate**: `40/40` unit tests passing, bit-exact descriptors/matches/inliers and `0.00e+00 m` 5-seed pose/error diff vs `baseline-v1`.
- **Stage B Pose-Graph Back-End** (`reports/audit/recon/d3_stage_b_timing.json`): `8136.92 ms` mean per query.

---

## Licences & References

- **SYNTHIA Dataset**: Provided by the Computer Vision Center (ADAS, Barcelona) for **non-commercial purposes only** under the **Creative Commons Attribution-NonCommercial-ShareAlike 3.0** licence (see `data/synthia/SYNTHIA-SEQS-04-SUMMER/LICENSE.txt`). Citation:
  > German Ros, Laura Sellart, Joanna Materzynska, David Vazquez, and Antonio M. Lopez, *"The SYNTHIA Dataset: A Large Collection of Synthetic Images for Semantic Segmentation of Urban Scenes"*, IEEE CVPR 2016, pp. 3234–3243.
- **X-View Paper**:
  > Abel Gawel, Carlo Del Don, Roland Siegwart, Juan Nieto, and Cesar Cadena, *"X-View: Graph-Based Semantic Multi-View Localization"*, IEEE Robotics and Automation Letters (RA-L), 2018.
- **InterDigital `GraphBasedSceneRegistration`**: Used strictly as a conceptual reference only. **No code was ported** from that repository; every module in `src/xview/` is an original implementation.
