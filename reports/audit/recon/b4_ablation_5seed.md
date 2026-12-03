# Task B4: 5-Seed Ablation Summary (`6a`, `6b`, `6c`, `6e`, `stride=2`)

- **Entry point**: canonical `xview.pipeline.run_evaluation` over `seeds 0..4` (`N=5` seeds per setting, block-bootstrap `L=15`, `B=1000`)
- **Rule**: pairwise differences are **conclusive** only when synchronized block-bootstrap 95% CIs are **non-overlapping**.

| Ablation | Setting | `Acc@20m` (5-seed mean ± std) | `Acc@20m` 95% CI | `n_inliers` PR AUC (± std) | PR AUC 95% CI | P@R=0.20 | Phase 2A (`seed=42`) `Acc@20m` |
|---|---|---:|---:|---:|---:|---:|---:|
| 6a | n=200, m=3 | 27.52% ± 1.48% | [18.44%, 37.16%] | 0.6490 ± 0.0264 | [0.4012, 0.7946] | 89.90% | 27.52% |
| 6a | n=200, m=4 | 21.47% ± 1.42% | [14.13%, 29.59%] | 0.6162 ± 0.0419 | [0.4019, 0.7556] | 87.00% | 21.79% |
| 6a | n=200, m=5 | 16.06% ± 1.55% | [9.86%, 23.40%] | 0.5691 ± 0.0358 | [0.2606, 0.7592] | 93.35% | 16.51% |
| 6a | n=500, m=3 | 13.07% ± 0.99% | [7.34%, 19.82%] | 0.2405 ± 0.0468 | [0.1283, 0.4025] | 31.22% | 12.16% |
| 6a | n=500, m=5 | 22.61% ± 1.24% | [14.13%, 31.24%] | 0.6144 ± 0.0360 | [0.3536, 0.7877] | 92.76% | 18.58% |
| 6b | L=15 frames | 16.44% ± 2.15% | [10.68%, 22.93%] | 0.4314 ± 0.0571 | [0.2561, 0.5678] | 61.66% | 15.54% |
| 6b | L=30 frames | 21.47% ± 1.42% | [14.13%, 29.59%] | 0.6162 ± 0.0419 | [0.4019, 0.7556] | 87.00% | 21.79% |
| 6c | merge=5m | 27.20% ± 0.93% | [16.79%, 38.49%] | 0.6427 ± 0.0286 | [0.4008, 0.7941] | 89.71% | 25.46% |
| 6c | merge=10m | 21.47% ± 1.42% | [14.13%, 29.59%] | 0.6162 ± 0.0419 | [0.4019, 0.7556] | 87.00% | 21.79% |
| 6c | merge=20m | 6.61% ± 0.70% | [4.45%, 8.94%] | 0.1718 ± 0.0635 | [0.0724, 0.2933] | 15.59% | 6.19% |
| 6e | static | 21.06% ± 0.50% | [13.85%, 28.40%] | 0.6071 ± 0.0264 | [0.4057, 0.7316] | 85.00% | 24.08% |
| 6e | dynamic | 0.18% ± 0.30% | [0.00%, 0.55%] | 0.0016 ± 0.0026 | [0.0000, 0.0051] | nan% | 0.23% |
| 6e | all | 21.47% ± 1.42% | [14.13%, 29.59%] | 0.6162 ± 0.0419 | [0.4019, 0.7556] | 87.00% | 21.79% |

## Panel Conclusiveness (Non-Overlapping 95% CI Rule)

- **Fig. 6a**: Best Acc@20m = n=200, m=3 (27.52%, 95% CI [18.44%, 37.16%]); disjoint (conclusive) vs: none; overlapping (inconclusive) vs: ['n=200, m=4', 'n=200, m=5', 'n=500, m=3', 'n=500, m=5']
- **Fig. 6b**: Best Acc@20m = L=30 frames (21.47%, 95% CI [14.13%, 29.59%]); disjoint (conclusive) vs: none; overlapping (inconclusive) vs: ['L=15 frames']
- **Fig. 6c**: Best Acc@20m = merge=5m (27.20%, 95% CI [16.79%, 38.49%]); disjoint (conclusive) vs: ['merge=20m']; overlapping (inconclusive) vs: ['merge=10m']
- **Fig. 6e**: Best Acc@20m = all (21.47%, 95% CI [14.13%, 29.59%]); disjoint (conclusive) vs: ['dynamic']; overlapping (inconclusive) vs: ['static']
