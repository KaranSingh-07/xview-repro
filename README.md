# X-View Reproduction (`SYNTHIA-SEQS-04-SUMMER`)

Clean-room Python reproduction of **X-View: Graph-Based Semantic Multi-View Localization** (Gawel et al., *IEEE Robotics and Automation Letters*, 2018) evaluated on `SYNTHIA-SEQS-04-SUMMER` (`Omni_F` database vs. `Omni_B` query).

---

## Repository Layout

- `configs/default.yaml` — All tunable parameters (dataset, classes, blobs, graph, descriptors, matching, back-end, evaluation, ablations).
- `configs/conventions.yaml` — Discovered SYNTHIA camera-axis convention (`P = -I_3`, `depth_mode: z`).
- `src/xview/` — Core library (`dataset.py`, `geometry.py`, `blobs.py`, `graph.py`, `descriptors.py`, `matching.py`, `backend.py`, `metrics.py`, `pipeline.py`).
- `scripts/` — Data checks (`check_data.py`, `discover_conventions.py`), visualisations (`viz_graph.py`, `diagnose_matching.py`, `make_figs.py`), and evaluation runners (`run_eval.py`, `run_phase5.py`).
- `tests/` — Unit tests across Phases 1–5 (`pytest`).
- `docs/assumptions.md` & `docs/deviations.md` — Tracked open choices (**A1–A17**) and deliberate departures (**D1–D4**).
- `reports/` — Generated CSVs, summaries, diagnostic PNGs, Stage B comparison (`stage_b_summary.yaml`), and `results_vs_paper.md`.
- `audit/` — Read-only verification bundle (`AUDIT_BUNDLE.md`, `05_metrics.md`, `audit_metrics.py`, diagnostic plots) for pre-fix Stage A CSVs.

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

---

## Expected Runtime

Measured on **Intel(R) Core(TM) Ultra 7 155H** (`OMP_NUM_THREADS=1`):

- **Initial `SequenceCache` extraction** (901 `Omni_F` + 901 `Omni_B` frames, cached to `reports/.seq_cache.pkl`): ~6 min once.
- **Single-query latency breakdown (Table I style)**:
  - Blob extraction (1 frame): ~301 ms
  - Query graph construction (`G_q`): ~48 ms
  - Random-walk descriptor generation: ~117 ms
  - Inverted-index matching: ~278 ms
  - Geometric back-end (Stage A RANSAC + Gauss-Newton): ~373 ms
  - **Total per query**: ~1,117 ms
- **5-seed full evaluation** (`stride=1`, 872 windows/seed): ~10–12 min per seed (~55 min for all 5 seeds using the blob cache).
- **All Phase 5 ablations** (`stride=2`, 436 windows/setting): ~35–45 min.

---

## Licences & References

- **SYNTHIA Dataset**: Provided by the Computer Vision Center (ADAS, Barcelona) for **non-commercial purposes only** under the **Creative Commons Attribution-NonCommercial-ShareAlike 3.0** licence (see `data/synthia/SYNTHIA-SEQS-04-SUMMER/LICENSE.txt`). Citation:
  > German Ros, Laura Sellart, Joanna Materzynska, David Vazquez, and Antonio M. Lopez, *"The SYNTHIA Dataset: A Large Collection of Synthetic Images for Semantic Segmentation of Urban Scenes"*, IEEE CVPR 2016, pp. 3234–3243.
- **X-View Paper**:
  > Abel Gawel, Carlo Del Don, Roland Siegwart, Juan Nieto, and Cesar Cadena, *"X-View: Graph-Based Semantic Multi-View Localization"*, IEEE Robotics and Automation Letters (RA-L), 2018.
- **InterDigital `GraphBasedSceneRegistration`**: Used strictly as a conceptual reference only. **No code was ported** from that repository; every module in `src/xview/` is an original implementation.
