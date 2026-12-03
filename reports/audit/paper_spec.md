# Paper & Official Repository Specification Audit (`ethz-asl/x-view` & Gawel et al., RA-L 2018)

## Verification Sources Checked

1. **Official Repository (`https://github.com/ethz-asl/x-view`)**:
   - Cloned commit: `df5692775371c2a3f9c89569c04ba2725f88a83f` (`refs/heads/master`, only branch/ref).
   - Contents: ONLY `README.md` (`README.md:1-2`: `# X-View` / `Semantic global localization, coming soon.`), zero C++/Python implementation files (`CONFIRMED-FROM-CODE`).
   - Implication: Code-only parameters/details cannot be confirmed from `ethz-asl/x-view` and are tagged `UNKNOWN` wherever absent from the published paper.
2. **Published Paper**:
   - Abel Gawel, Carlo Del Don, Roland Siegwart, Juan Nieto, Cesar Cadena, *"X-View: Graph-Based Semantic Multi-View Localization"*, IEEE Robotics and Automation Letters (RA-L), 2018; preprint `arXiv:1709.09905v3` (16 Feb 2018; PDF pp. 1–9, article pp. 1–8).

---

## Specification Answers (a)–(f)

### (a) How the consensus value (`s`) used as the PR threshold (`t_c`) is computed and where it is applied
- **Where `t_c` is applied (`CONFIRMED-FROM-PAPER`, `arXiv:1709.09905v3` article p. 5 / PDF p. 6, Sec. IV-C)**:
  > *"For the PR curves, we vary the consistency threshold $t_c$ that is applied on the RANSAC-based rejection, i.e., the acceptable deviation from the consensus transformation between query and database graph vertices. The localization estimation yields a positive vote for an estimated consensus value $s$ of $s \le t_c$ and a negative vote otherwise."*
- **Exact algebraic formula for $s$ and numeric $t_c$ grid (`UNKNOWN`)**:
  - Not present in `ethz-asl/x-view` (`README.md:1-2` only).
  - The paper describes $s$ qualitatively as the *"estimated consensus value"* / *"acceptable deviation from the consensus transformation"* (`Sec. IV-C`), without giving an equation (e.g., RMS residual vs. mean residual vs. max residual vs. inverse inlier count), units, or the numeric sweep range of $t_c$.

### (b) RANSAC parameters and how outliers are rejected
- **Role of RANSAC (`CONFIRMED-FROM-PAPER`, `arXiv:1709.09905v3` article p. 4 / PDF p. 5, Sec. III-E)**:
  > *"Optionally, the algorithm also allows to reject matching constraints in a sample consensus manner, using RANSAC on all constraints between $G_q$ and $G_{db}$, excluding the specific constraints from the optimization objective."*
- **Candidate selection before RANSAC (`CONFIRMED-FROM-PAPER`, article p. 3–4 / PDF p. 4–5, Sec. III-D)**:
  - Query descriptor rows are matched against database descriptor rows (`score s in [0, 1]`); *"the $k$ matches with highest similarity score are selected for estimating the location of the query graph inside the database map."*
- **Numeric RANSAC & matching hyperparameters (`UNKNOWN`)**:
  - Not present in `ethz-asl/x-view` (`README.md:1-2` only) and omitted from the paper: minimal sample size (e.g. 3-point), iteration count (`ransac_iters`), RANSAC distance/consensus threshold, minimum consensus inlier count, and `top_k` ($k$). *(In our reproduction, `k=5`, `ransac_iters=1000`, `inlier_thresh_m=5.0` are local assumptions `A13–A15`.)*

### (c) How the final pose is initialized and optimized
- **Formulation & optimizer (`CONFIRMED-FROM-PAPER`, `arXiv:1709.09905v3` article p. 4 / PDF p. 5, Sec. III-E, Eq. 1)**:
  - Minimizes a negative log-posterior $E = \sum \theta_i$ with quadratic factor terms $\theta_i = e_i^T \Omega_i e_i$ over vertex positions $p_i$ and robot poses $c_i$:
    $$c_i^* = \arg\min_{c_i} \sum \Theta(p_i, c_i)$$
    combining matching constraints $\Theta_M(p_i)$, robot-to-vertex observation constraints $\Theta_V(p_i, c_i)$, and robot odometry constraints $\Theta_O(c_i)$ (*note: Eq. 1 in the preprint prints a typo $\{\Theta_M(p_i), \Theta_V(p_i, c_i), \Theta_V(p_i)\}$ instead of $\Theta_O(c_i)$*).
  - *"This optimization is carried out by a non-linear Gauss-Newton optimizer."*
- **Translation initialization (`CONFIRMED-FROM-PAPER`, article p. 4 / PDF p. 5, Sec. III-E)**:
  - *"We initialize the robot position at the mean location of all matching vertices' locations from $G_{db}$."*
- **Orientation initialization, information matrices $\Omega_i$, and solver parameters (`UNKNOWN`)**:
  - Not stated in paper or `ethz-asl/x-view` (`README.md:1-2`): initial orientation prior, exact residual vector definitions in $\Theta_M, \Theta_V, \Theta_O$, weighting matrices $\Omega_i$, iteration cap, convergence tolerance, and line-search/damping parameters.

### (d) What the published timing measurements include
- **Exact Table I numbers & hardware (`CONFIRMED-FROM-PAPER`, `arXiv:1709.09905v3` article p. 7 / PDF p. 8, Table I & Sec. IV-D)**:
  - Single core of an **Intel Xeon E3-1226 CPU @ 3.30GHz**, reported as *"means and standard deviations per frame on the best performing configurations on SYNTHIA and Airsim"*:
    - **Blob extraction**: `2.73 ± 0.65 ms` (SYNTHIA) / `1.76 ± 0.26 ms` (Airsim)
    - **Construction of $G_q$**: `337.39 ± 92.81 ms` (SYNTHIA) / `257.40 ± 28.30 ms` (Airsim)
    - **Random Walks Generation**: `1.38 ± 0.82 ms` (SYNTHIA) / `1.07 ± 0.56 ms` (Airsim)
    - **Matching $G_q$ to $G_{db}$**: `7.30 ± 4.51 ms` (SYNTHIA) / `4.33 ± 1.25 ms` (Airsim)
    - **Localization Back-End**: `22.50 ± 9.71 ms` (SYNTHIA) / `5.15 ± 0.63 ms` (Airsim)
    - **Total**: **`371.3 ± 108.5 ms`** (SYNTHIA) / **`269.71 ± 31.0 ms`** (Airsim)
  - Sec. IV-D notes: *"the construction of $G_q$ has by far the largest contribution, due to iteratively matching and merging frames into $G_q$. As the graphs in SYNTHIA consider more classes and smaller merging distances, these generally contain more vertices and therefore longer computational times."*
- **Ambiguities in Table I timing scope (`UNKNOWN`)**:
  - Paper uses segmented inputs (`SYNTHIA` ground truth or precomputed segmentation) so CNN inference time is not included, *"per frame"* vs. multi-frame submap accumulation window (`15` vs. `30` frames) in Table I is not explicitly decomposed, and exact division of 3D centroid computation between `Blob extraction` (`2.73 ms`) and `Construction of G_q` (`337.39 ms`) is `UNKNOWN` without source code.

### (e) Graph construction parameters (edge radius, merge distance, minimum blob size, classes)
- **Morphology (`CONFIRMED-FROM-PAPER`, `arXiv:1709.09905v3` article p. 2–3 / PDF p. 3–4, Sec. III-B)**: Dilate then erode blobs with magnitude **`4 pixels`**.
- **Vertex positioning & merging (`CONFIRMED-FROM-PAPER`, article p. 3, 6, 7 / PDF p. 4, 7, 8)**:
  - Merge close instances of the same class at the 3D centroid location of their **first observation** (*"vertices' first observation"*).
  - SYNTHIA best merge distance = **`10 m`** (`article p. 6 / PDF p. 7`, Fig. 6c discussion; `15 m` for Airsim and StreetView). Exact values for the other two Fig. 6c settings (*"Dense"*, *"Coarse"*) are `UNKNOWN`.
- **Query graph size (`CONFIRMED-FROM-PAPER`, article p. 5 / PDF p. 6, Sec. IV-D)**: Expected query submap size is **`20–40 vertices`** (`article p. 5`, Fig. 6a discussion).
- **Random-walk descriptor defaults (`CONFIRMED-FROM-PAPER`, article p. 5 / PDF p. 6, Fig. 6a)**: `n = 200`, `m ∈ [3, 5]` (`n=200, m=3` best curve shown in Fig. 6a legend); non-backtracking & duplicate exclusion described as optional strategies (`Sec. III-C`, article p. 3).
- **SYNTHIA semantic classes (`CONFIRMED-FROM-PAPER`, article p. 5 / PDF p. 6, Sec. IV-B)**:
  - Kept **`8` classes**: `building, street, sidewalk, fence, vegetation, pole, car, sign` (SYNTHIA IDs `2, 3, 4, 5, 6, 7, 8, 9`).
  - Rejected **`4` classes**: `sky, pedestrian, cyclist, lanemarking`. *(Paper counts 12 named classes + Void = 13; `Traffic-light` ID 15 is not in the kept list.)*
- **Edge radius (`edge_radius_m`), minimum blob pixel area (`min_blob_px`), max depth, connectivity, centroid statistic (`UNKNOWN`)**:
  - Paper states *"reject blobs smaller than a minimum pixel count"* (`Sec. III-B`) and *"fulfilling a proximity requirement"* (`Sec. III-B`) using Euclidean 3D distance + consecutive-frame edges, without specifying any numeric values (`min_blob_px`, `edge_radius_m`, `max_depth_m`), connected-component connectivity (4 vs. 8), or mean vs. median centroid calculation.

### (f) How precision and recall are computed in any evaluation code
- **Official code check (`UNKNOWN`)**: `ethz-asl/x-view` (`df56927`) contains only `README.md` (`L1-2`), so no reference evaluation implementation is available.
- **Paper definition (`CONFIRMED-FROM-PAPER`, `arXiv:1709.09905v3` article p. 5 / PDF p. 6, Sec. IV-C)**:
  - True/false localization threshold: $t_L = 20\text{ m}$ for SYNTHIA and StreetView ($30\text{ m}$ for Airsim), testing $\|c_i^* - c_{gt}\| \le t_L$ (`Sec. IV-C` & Fig. 6 caption).
  - Acceptance threshold: $s \le t_c$ yields positive vote, $s > t_c$ yields negative vote (`Sec. IV-C`).
- **Undefined PR corner cases (`UNKNOWN`)**: Explicit recall denominator (`TP / N_all` vs. `TP / N_correct_within_tL`) and `0/0` precision handling when `n_accepted == 0` are not printed in the paper and cannot be checked in `ethz-asl/x-view`.

---

## Summary of `UNKNOWN` Items Needing User / Project Decision

1. Numeric `min_blob_px`, `max_depth_m`, `edge_radius_m`, and connected-component connectivity (`4` vs. `8`) (currently `A5–A7, A10`: `500 px`, `null` w/ `100 m` dataset clip, `20 m`, `8`-conn).
2. Exact formula of `s` / consensus score for PR curves (`s <= t_c` RMS residual vs. `n_inliers >= tau` vs. combined metric) and `t_c` sweep definition.
3. RANSAC hyperparameters (`ransac_iters=1000`, `inlier_thresh_m=5.0`, `top_k=5`) and Stage A (`T_db_q`) vs. Stage B (pose-graph optimization) back-end selection.
4. Evaluation code edge cases (`recall` denominator `TP / (TP + FN)` vs. `TP / N`, `precision` at zero acceptances) — unavailable from `ethz-asl/x-view` unless an alternative reference implementation is supplied.
