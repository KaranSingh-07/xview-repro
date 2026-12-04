# Documentation Index

| Document | Path | What It Covers |
|---|---|---|
| Repository guide | [README.md](../README.md) | Overview, benchmark summary, annotated file tree, setup, and run commands |
| Assumptions register | [assumptions.md](assumptions.md) | Design choices (`A1`–`A17`) where the X-View paper leaves parameters unspecified |
| Deviations register | [deviations.md](deviations.md) | Intentional departures (`D1`–`D5`) from the paper or reference notes, including RNG handling, SYNTHIA axis convention, Gauss-Newton initialization, and `float32` ray-grid caching |
| Paper specification notes | [paper_spec.md](paper_spec.md) | Line-by-line record of parameters verified in Gawel et al. (`arXiv:1709.09905v3`) and items absent from both the paper and `ethz-asl/x-view` |
| Final audit report | [XView_Audit_Report.md](../report/XView_Audit_Report.md) | Complete accuracy decomposition (`Q1`–`Q3`), runtime comparison before/after optimization, caveats, and next steps ([PDF](../report/XView_Audit_Report.pdf)) |
| Accuracy findings | [accuracy_findings.md](../results/accuracy_findings.md) | Detailed 5-seed reconciliation, graph-size bins, operating-point arithmetic, ablation CIs, within-bin `-s` AUROC, and Dev/Held-Out spatial overlap |
| Runtime comparison | [timing_comparison.md](../results/timing/timing_comparison.md) | Per-stage single-thread runtime comparison (unpinned baseline, pinned baseline, vectorized Stage A, verification run, and Paper Table I) |
| Profiler hotspots | [profile_summary.md](../results/profile_summary.md) | Top-5 `cProfile` bottlenecks per pipeline stage across the 30 benchmark windows |
| Sensitivity summary | [sensitivity_summary.md](../results/tables/sensitivity_summary.md) | 5-seed parameter sweeps over `backend.inlier_thresh_m` (`5–20 m`) and `blobs.min_blob_px` (`500–2000 px`) |
| Graph statistics summary | [graph_stats_summary.md](../results/tables/graph_stats_summary.md) | Vertex/edge/degree distributions for database graph `G_db` and all 872 30-frame query windows `G_q` |
| Audit script guide | [scripts/audit/README.md](../scripts/audit/README.md) | Input/output dependency matrix, dataset requirements, and execution order for all audit scripts |
