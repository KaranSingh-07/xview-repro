# Per-Stage `cProfile` Hotspots (30 Benchmark Windows, Single-Thread)

Profiles captured over the 30 windows in [bench_windows.json](reference/bench_windows.json) (`seed=0`, `OMP/MKL/OPENBLAS=1`, CPU 0 pinned).

## Stage (e): Back-end (`ransac_rigid` + `refine_gauss_newton`) [Baseline ~131.5 ms/q]

| Rank | Function (`file:line:name`) | Calls (30w) | Total Self Time (ms) | Cum Time (ms) |
|---:|---|---:|---:|---:|
| 1 | `backend.py:224:ransac_rigid` | 30 | 1188.99 | 7470.30 |
| 2 | `backend.py:155:fit_rigid_umeyama` | 27512 | 944.49 | 3496.54 |
| 3 | `_linalg.py:1666:svd` | 27542 | 631.65 | 1019.28 |
| 4 | `numeric.py:1562:cross` | 27454 | 606.18 | 1896.51 |
| 5 | `~:0:<method 'reduce' of 'numpy.ufunc' objects>` | 111057 | 504.75 | 504.75 |

## Stage (a): Blob Extraction (`extract_blobs`, 1 frame) [Baseline ~179.7 ms/q]

| Rank | Function (`file:line:name`) | Calls (30w) | Total Self Time (ms) | Cum Time (ms) |
|---:|---|---:|---:|---:|
| 1 | `blobs.py:114:extract_blobs` | 30 | 4407.86 | 8895.55 |
| 2 | `~:0:<method 'partition' of 'numpy.ndarray' objects>` | 580 | 973.76 | 973.76 |
| 3 | `geometry.py:19:backproject` | 30 | 781.52 | 1463.23 |
| 4 | `~:0:<connectedComponentsWithStats>` | 224 | 703.55 | 703.55 |
| 5 | `shape_base.py:378:stack` | 30 | 624.07 | 624.36 |

## Stage (d): Descriptor Matching (`match`) [Baseline ~108.5 ms/q]

| Rank | Function (`file:line:name`) | Calls (30w) | Total Self Time (ms) | Cum Time (ms) |
|---:|---|---:|---:|---:|
| 1 | `matching.py:112:match` | 30 | 10772.74 | 14236.65 |
| 2 | `~:0:<built-in method builtins.min>` | 11806414 | 2564.86 | 2564.86 |
| 3 | `~:0:<built-in method builtins.sorted>` | 1854 | 266.45 | 351.83 |
| 4 | `~:0:<method 'get' of 'dict' objects>` | 183932 | 146.07 | 146.07 |
| 5 | `matching.py:102:lookup` | 183932 | 113.20 | 259.27 |

## Stage (c): Random-Walk Descriptors (`random_walk_descriptors`) [Baseline ~56.2 ms/q]

| Rank | Function (`file:line:name`) | Calls (30w) | Total Self Time (ms) | Cum Time (ms) |
|---:|---|---:|---:|---:|
| 1 | `descriptors.py:133:random_walk_descriptors` | 30 | 5821.59 | 7346.44 |
| 2 | `~:0:<built-in method builtins.len>` | 2115694 | 588.70 | 588.70 |
| 3 | `~:0:<method 'append' of 'list' objects>` | 1411116 | 524.81 | 524.81 |
| 4 | `~:0:<method 'add' of 'set' objects>` | 320886 | 159.92 | 159.92 |
| 5 | `~:0:<method 'tolist' of 'numpy.ndarray' objects>` | 1854 | 146.39 | 146.39 |

## Stage (b2): Query Graph Construction (`SemanticGraph.add_frame`, unoptimized reference) [Baseline ~27.6 ms/q]

| Rank | Function (`file:line:name`) | Calls (30w) | Total Self Time (ms) | Cum Time (ms) |
|---:|---|---:|---:|---:|
| 1 | `graph.py:224:_find_or_create_vertex` | 17414 | 453.99 | 1611.35 |
| 2 | `shape_base.py:78:atleast_2d` | 18964 | 288.62 | 397.60 |
| 3 | `_linalg.py:2598:norm` | 18964 | 251.53 | 455.00 |
| 4 | `shape_base.py:218:vstack` | 18964 | 239.63 | 654.84 |
| 5 | `graph.py:268:_add_edges_for_frame` | 900 | 201.04 | 703.61 |
