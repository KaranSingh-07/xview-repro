"""
Geometric localisation back-end for X-View reproduction (Sec. III-E).

Stage A (default):
  1. ``ransac_rigid``: reflection-safe 3-point Kabsch/Umeyama RANSAC over
     matched query/DB vertex pairs, returning ``(T_db_q, inlier_mask, s)``
     where ``s`` is the RMS residual (metres) over inliers (``inf`` if < 3).
  2. ``refine_gauss_newton``: nonlinear least-squares refinement on ``SE(3)``
     with an axis-angle local parametrisation over the inlier pairs.
  3. Final frame pose in the DB frame: ``T_db_cam_j = T_db_q @ T_local_cam(j)``.

Paper reference
---------------
Sec. III-E: Global Localization / Geometric Consistency Back-End.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from xview.geometry import invert, transform_points
from xview.graph import SemanticGraph


@dataclass(frozen=True)
class BackendConfig:
    """Configuration for localisation back-end (from ``configs/default.yaml``).

    Attributes
    ----------
    mode : ``"stage_a"`` | ``"stage_b"``
        Back-end solver mode (Stage A default).
    ransac_iters : int
        Number of 3-point RANSAC iterations.
    inlier_thresh_m : float
        Euclidean residual threshold (metres) for an inlier pair.
    gn_max_iters : int
        Maximum Gauss-Newton refinement iterations.
    gn_tol : float
        Convergence tolerance on parameter update norm.
    gn_damping : float
        Diagonal Levenberg-Marquardt damping for the 6×6 linear solve.
    stage_b_w_match : float
        Weight for Stage B matching residuals (1/m).
    stage_b_w_odom_trans : float
        Weight for Stage B odometry translation residuals (1/m).
    stage_b_w_odom_rot : float
        Weight for Stage B odometry rotation residuals (1/rad).
    stage_b_w_obs : float
        Weight for Stage B robot-to-vertex observation residuals (1/m).
    stage_b_max_nfev : int
        Maximum function evaluations for Stage B solver.
    """

    mode: str = "stage_a"
    ransac_iters: int = 1000
    inlier_thresh_m: float = 5.0
    gn_max_iters: int = 20
    gn_tol: float = 1e-6
    gn_damping: float = 1e-9
    stage_b_w_match: float = 1.0
    stage_b_w_odom_trans: float = 5.0
    stage_b_w_odom_rot: float = 10.0
    stage_b_w_obs: float = 1.0
    stage_b_max_nfev: int = 50

    @classmethod
    def from_dict(cls, cfg: dict) -> BackendConfig:
        """Construct ``BackendConfig`` from parsed ``configs/default.yaml`` dict."""
        b = cfg["backend"]
        return cls(
            mode=str(b["mode"]),
            ransac_iters=int(b["ransac_iters"]),
            inlier_thresh_m=float(b["inlier_thresh_m"]),
            gn_max_iters=int(b["gn_max_iters"]),
            gn_tol=float(b["gn_tol"]),
            gn_damping=float(b["gn_damping"]),
            stage_b_w_match=float(b.get("stage_b_w_match", 1.0)),
            stage_b_w_odom_trans=float(b.get("stage_b_w_odom_trans", 5.0)),
            stage_b_w_odom_rot=float(b.get("stage_b_w_odom_rot", 10.0)),
            stage_b_w_obs=float(b.get("stage_b_w_obs", 1.0)),
            stage_b_max_nfev=int(b.get("stage_b_max_nfev", 50)),
        )


@dataclass(frozen=True)
class PoseEstimate:
    """Result of localising a query window against ``G_db``.

    Attributes
    ----------
    T_db_cam_j : np.ndarray, shape (4, 4), dtype float64
        Estimated pose of the last window frame ``j`` in the DB world frame.
    T_db_q : np.ndarray, shape (4, 4), dtype float64
        Rigid alignment mapping query local coordinates into DB coordinates.
    inlier_mask : np.ndarray, shape (M,), dtype bool
        Boolean mask over input correspondence pairs.
    s : float
        Inlier RMS residual in metres (``np.inf`` if fewer than 3 inliers).
    n_inliers : int
        Count of inlier correspondences.
    """

    T_db_cam_j: np.ndarray
    T_db_q: np.ndarray
    inlier_mask: np.ndarray
    s: float
    n_inliers: int


# =====================================================================
# SE(3) / SO(3) helpers
# =====================================================================

def _skew(v: np.ndarray) -> np.ndarray:
    """Return 3×3 skew-symmetric matrix ``[v]_x`` for vector ``v (3,)``."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _so3_exp(omega: np.ndarray) -> np.ndarray:
    """Exponential map ``so(3) -> SO(3)`` via Rodrigues' formula.

    Parameters
    ----------
    omega : np.ndarray, shape (3,), dtype float64
        Axis-angle rotation vector (radians).

    Returns
    -------
    np.ndarray, shape (3, 3), dtype float64
        Proper rotation matrix with ``det(R) = +1``.
    """
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64) + _skew(omega)
    k = omega / theta
    K = _skew(k)
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(theta) * K
        + (1.0 - np.cos(theta)) * (K @ K)
    )


def fit_rigid_umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute reflection-safe rigid transform ``T_dst_src`` minimising squared error.

    Solves ``min_{R in SO(3), t} sum_i ||R @ src_i + t - dst_i||^2`` using SVD
    with ``det(R) = +1`` enforced (never a reflection).

    Parameters
    ----------
    src : np.ndarray, shape (K, 3), dtype float64
        Source 3-D points in metres (``K >= 3``).
    dst : np.ndarray, shape (K, 3), dtype float64
        Target 3-D points in metres (``K >= 3``).

    Returns
    -------
    np.ndarray, shape (4, 4), dtype float64
        Proper rigid transform ``T_dst_src`` with ``det(R) = +1``.

    Paper reference: Sec. III-E (3-point rigid alignment).
    """
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    if src_f.shape != dst_f.shape or src_f.ndim != 2 or src_f.shape[1] != 3:
        raise ValueError(f"Expected matching (K, 3) arrays, got {src_f.shape} and {dst_f.shape}")
    if src_f.shape[0] < 3:
        raise ValueError(f"Need at least 3 points for rigid fit, got {src_f.shape[0]}")

    mu_s = np.mean(src_f, axis=0)
    mu_d = np.mean(dst_f, axis=0)
    X = src_f - mu_s
    Y = dst_f - mu_d

    H = Y.T @ X  # (3, 3)
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    t = mu_d - R @ mu_s

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _unpack_pairs(
    pairs: tuple[np.ndarray, np.ndarray] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalise correspondence input to ``(q_idx (M,), db_idx (M,))`` int64 arrays."""
    if isinstance(pairs, tuple):
        q_idx = np.asarray(pairs[0], dtype=np.int64).ravel()
        db_idx = np.asarray(pairs[1], dtype=np.int64).ravel()
    else:
        arr = np.asarray(pairs, dtype=np.int64)
        if arr.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected pairs shape (M, 2), got {arr.shape}")
        q_idx = arr[:, 0]
        db_idx = arr[:, 1]
    if q_idx.shape != db_idx.shape:
        raise ValueError(f"Mismatched pair lengths: {q_idx.shape} vs {db_idx.shape}")
    return q_idx, db_idx


# =====================================================================
# Stage A: 3-point RANSAC + SE(3) Gauss-Newton refinement
# =====================================================================

def ransac_rigid(
    q_pos: np.ndarray,
    db_pos: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray] | np.ndarray,
    cfg: BackendConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate ``T_db_q`` using reflection-safe 3-point RANSAC.

    Parameters
    ----------
    q_pos : np.ndarray, shape (N_q, 3), dtype float64
        Query vertex positions (metres, query local frame).
    db_pos : np.ndarray, shape (N_db, 3), dtype float64
        Database vertex positions (metres, DB world frame).
    pairs : tuple[np.ndarray, np.ndarray] | np.ndarray
        Correspondence pairs ``(q_idx, db_idx)`` or ``(M, 2)`` array.
    cfg : BackendConfig
        Provides ``ransac_iters`` and ``inlier_thresh_m``.
    rng : np.random.Generator
        Explicit random number generator.

    Returns
    -------
    T_db_q : np.ndarray, shape (4, 4), dtype float64
        Rigid transform mapping query local coordinates into DB coordinates
        with ``det(R) = +1``.
    inlier_mask : np.ndarray, shape (M,), dtype bool
        Inlier mask over ``pairs``.
    s : float
        Inlier RMS residual in metres (``np.inf`` if fewer than 3 inliers).

    Paper reference: Sec. III-E (RANSAC geometric verification).
    """
    q_idx, db_idx = _unpack_pairs(pairs)
    M = len(q_idx)
    if M < 3:
        return np.eye(4, dtype=np.float64), np.zeros(M, dtype=bool), float("inf")

    P_q = np.asarray(q_pos, dtype=np.float64)[q_idx]      # (M, 3)
    P_db = np.asarray(db_pos, dtype=np.float64)[db_idx]   # (M, 3)

    thresh = cfg.inlier_thresh_m
    samples = rng.integers(0, M, size=(cfg.ransac_iters, 3))

    # Vectorised validity checks (distinct sample indices, distinct q/db vertices, non-collinear)
    i0 = samples[:, 0]
    i1 = samples[:, 1]
    i2 = samples[:, 2]
    valid = (i0 != i1) & (i0 != i2) & (i1 != i2)
    valid &= (q_idx[i0] != q_idx[i1]) & (q_idx[i0] != q_idx[i2]) & (q_idx[i1] != q_idx[i2])
    valid &= (db_idx[i0] != db_idx[i1]) & (db_idx[i0] != db_idx[i2]) & (db_idx[i1] != db_idx[i2])

    valid_samples = samples[valid]
    if valid_samples.shape[0] == 0:
        return np.eye(4, dtype=np.float64), np.zeros(M, dtype=bool), float("inf")

    Q_tri = P_q[valid_samples]   # (H, 3, 3)
    D_tri = P_db[valid_samples]  # (H, 3, 3)
    v1 = Q_tri[:, 1, :] - Q_tri[:, 0, :]
    v2 = Q_tri[:, 2, :] - Q_tri[:, 0, :]
    cx = v1[:, 1] * v2[:, 2] - v1[:, 2] * v2[:, 1]
    cy = v1[:, 2] * v2[:, 0] - v1[:, 0] * v2[:, 2]
    cz = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    non_col = (cx * cx + cy * cy + cz * cz) >= 1e-16

    Q_tri = Q_tri[non_col]
    D_tri = D_tri[non_col]
    H_ok = Q_tri.shape[0]
    if H_ok == 0:
        return np.eye(4, dtype=np.float64), np.zeros(M, dtype=bool), float("inf")

    # Batched reflection-safe Umeyama / Kabsch over all valid 3-point hypotheses
    mu_s = np.mean(Q_tri, axis=1)  # (H_ok, 3)
    mu_d = np.mean(D_tri, axis=1)  # (H_ok, 3)
    X = Q_tri - mu_s[:, None, :]   # (H_ok, 3, 3)
    Y = D_tri - mu_d[:, None, :]   # (H_ok, 3, 3)
    H_cov = np.einsum("hki,hkj->hij", Y, X)  # (H_ok, 3, 3)
    U, _, Vt = np.linalg.svd(H_cov)
    dets = np.linalg.det(np.matmul(U, Vt))
    U_scaled = U.copy()
    U_scaled[:, :, 2] *= np.where(dets >= 0.0, 1.0, -1.0)[:, None]
    R_all = np.matmul(U_scaled, Vt)  # (H_ok, 3, 3)
    t_all = mu_d - np.einsum("hij,hj->hi", R_all, mu_s)  # (H_ok, 3)

    # Evaluate inliers via single 2D dgemm + zero-copy in-place squared residuals
    P_q_T = np.ascontiguousarray(P_q.T)    # (3, M)
    P_db_T = np.ascontiguousarray(P_db.T)  # (3, M)
    thresh_sq = thresh * thresh

    best_count = 0
    best_rms = float("inf")
    best_h = -1
    chunk_size = 2048 if H_ok > 2048 else H_ok
    for start in range(0, H_ok, chunk_size):
        end = min(start + chunk_size, H_ok)
        C = end - start
        pts = (R_all[start:end].reshape(-1, 3) @ P_q_T).reshape(C, 3, M)
        pts += t_all[start:end, :, None]
        pts -= P_db_T[None, :, :]
        pts *= pts
        sq_res = pts[:, 0, :]
        sq_res += pts[:, 1, :]
        sq_res += pts[:, 2, :]

        masks_c = sq_res <= thresh_sq
        counts_c = np.sum(masks_c, axis=1)
        c_max = int(np.max(counts_c))
        if c_max < 3 or c_max < best_count:
            continue

        top_idx = np.flatnonzero(counts_c == c_max)
        sel_sq = sq_res[top_idx]
        sel_m = masks_c[top_idx]
        rms_vals = np.sqrt(np.sum(sel_sq * sel_m, axis=1) / float(c_max))
        best_local = int(np.argmin(rms_vals))
        cand_rms = float(rms_vals[best_local])
        if c_max > best_count or cand_rms < best_rms:
            best_count = c_max
            best_rms = cand_rms
            best_h = int(start + top_idx[best_local])

    if best_count < 3 or best_h < 0:
        return np.eye(4, dtype=np.float64), np.zeros(M, dtype=bool), float("inf")

    pts_best = (R_all[best_h] @ P_q_T).T + t_all[best_h]
    best_mask = np.linalg.norm(pts_best - P_db, axis=1) <= thresh
    if int(best_mask.sum()) < 3:
        return np.eye(4, dtype=np.float64), np.zeros(M, dtype=bool), float("inf")

    # Refit on all consensus inliers
    T_refit = fit_rigid_umeyama(P_q[best_mask], P_db[best_mask])
    res_refit = np.linalg.norm(transform_points(T_refit, P_q) - P_db, axis=1)
    mask_refit = res_refit <= thresh
    if int(mask_refit.sum()) >= best_count:
        final_mask = mask_refit
        T_final = fit_rigid_umeyama(P_q[final_mask], P_db[final_mask])
        res_final = np.linalg.norm(transform_points(T_final, P_q) - P_db, axis=1)
    else:
        final_mask = best_mask
        T_final = T_refit
        res_final = res_refit

    s = float(np.sqrt(np.mean(res_final[final_mask] ** 2)))
    return T_final, final_mask, s


def refine_gauss_newton(
    q_pos: np.ndarray,
    db_pos: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray] | np.ndarray,
    inlier_mask: np.ndarray,
    T_init: np.ndarray,
    cfg: BackendConfig,
) -> tuple[np.ndarray, float]:
    """Refine ``T_db_q`` on ``SE(3)`` over inlier pairs via Gauss-Newton.

    Minimises ``sum_{i in inliers} ||R @ p_q[i] + t - p_db[i]||^2`` with an
    axis-angle local parametrisation ``R <- R @ exp([dtheta]_x)``,
    ``t <- t + dt``.  Initialised with rotation and translation from ``T_init``
    (the reflection-safe Umeyama RANSAC refit) so iteration 0 begins at the
    consensus minimum.

    Parameters
    ----------
    q_pos : np.ndarray, shape (N_q, 3), dtype float64
        Query vertex positions (metres, query local frame).
    db_pos : np.ndarray, shape (N_db, 3), dtype float64
        Database vertex positions (metres, DB world frame).
    pairs : tuple[np.ndarray, np.ndarray] | np.ndarray
        Correspondence pairs ``(q_idx, db_idx)`` or ``(M, 2)``.
    inlier_mask : np.ndarray, shape (M,), dtype bool
        Boolean mask selecting inlier pairs.
    T_init : np.ndarray, shape (4, 4), dtype float64
        Initial rigid estimate from ``ransac_rigid``.
    cfg : BackendConfig
        Provides ``gn_max_iters``, ``gn_tol``, ``gn_damping``.

    Returns
    -------
    T_refined : np.ndarray, shape (4, 4), dtype float64
        Refined proper rigid transform ``T_db_q`` with ``det(R) = +1``.
    s : float
        Final RMS residual (metres) over the inliers (``inf`` if < 3 inliers).

    Paper reference: Sec. III-E (nonlinear SE(3) refinement).
    """
    mask = np.asarray(inlier_mask, dtype=bool).ravel()
    if int(mask.sum()) < 3:
        return np.asarray(T_init, dtype=np.float64).copy(), float("inf")

    q_idx, db_idx = _unpack_pairs(pairs)
    P_q = np.asarray(q_pos, dtype=np.float64)[q_idx[mask]]    # (K, 3)
    P_db = np.asarray(db_pos, dtype=np.float64)[db_idx[mask]] # (K, 3)
    K_pts = P_q.shape[0]

    # Rotation and translation from Umeyama RANSAC refit
    R = np.asarray(T_init[:3, :3], dtype=np.float64).copy()
    # Re-project R onto SO(3) to guarantee det = +1
    U, _, Vt = np.linalg.svd(R)
    d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    t = np.asarray(T_init[:3, 3], dtype=np.float64).copy()

    def _cost_and_res(R_cur: np.ndarray, t_cur: np.ndarray) -> tuple[float, np.ndarray]:
        r = (R_cur @ P_q.T).T + t_cur[None, :] - P_db  # (K, 3)
        return float(np.sum(r * r)), r

    cur_cost, res = _cost_and_res(R, t)
    I3 = np.eye(3, dtype=np.float64)
    I6 = np.eye(6, dtype=np.float64)

    for _ in range(cfg.gn_max_iters):
        # Vectorised normal equations H = J^T J, g = J^T r
        # J_i = [-R @ [p_{q,i}]_x,  I_3]  (K, 3, 6)
        px = P_q[:, 0]
        py = P_q[:, 1]
        pz = P_q[:, 2]
        skews = np.zeros((K_pts, 3, 3), dtype=np.float64)
        skews[:, 0, 1] = -pz
        skews[:, 0, 2] = py
        skews[:, 1, 0] = pz
        skews[:, 1, 2] = -px
        skews[:, 2, 0] = -py
        skews[:, 2, 1] = px

        J_rot = -np.matmul(R[None, :, :], skews)  # (K, 3, 3)
        J_all = np.empty((K_pts, 3, 6), dtype=np.float64)
        J_all[:, :, :3] = J_rot
        J_all[:, :, 3:] = I3[None, :, :]
        H = np.einsum("kij,kil->jl", J_all, J_all)
        g = np.einsum("kij,ki->j", J_all, res)

        dx = -np.linalg.solve(H + cfg.gn_damping * I6, g)
        if float(np.linalg.norm(dx)) < cfg.gn_tol:
            break

        # Backtracking line search to guarantee monotone descent
        alpha = 1.0
        accepted = False
        for _ls in range(10):
            dtheta = alpha * dx[:3]
            dt = alpha * dx[3:]
            R_try = R @ _so3_exp(dtheta)
            t_try = t + dt
            new_cost, new_res = _cost_and_res(R_try, t_try)
            if new_cost <= cur_cost + 1e-12:
                R, t, cur_cost, res = R_try, t_try, new_cost, new_res
                accepted = True
                break
            alpha *= 0.5

        if not accepted or alpha * float(np.linalg.norm(dx)) < cfg.gn_tol:
            break

    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, :3] = R
    T_out[:3, 3] = t
    s = float(np.sqrt(cur_cost / float(K_pts)))
    return T_out, s


def localize_query_stage_a(
    g_q: SemanticGraph,
    g_db: SemanticGraph,
    pairs: tuple[np.ndarray, np.ndarray] | np.ndarray,
    T_local_cam_j: np.ndarray,
    cfg: BackendConfig,
    rng: np.random.Generator,
) -> PoseEstimate:
    """Run Stage A (RANSAC + Gauss-Newton) and return last-frame pose in DB frame.

    Parameters
    ----------
    g_q : SemanticGraph
        Query submap graph in local odometry frame.
    g_db : SemanticGraph
        Database graph in world frame.
    pairs : tuple[np.ndarray, np.ndarray] | np.ndarray
        Candidate correspondences ``(q_idx, db_idx)``.
    T_local_cam_j : np.ndarray, shape (4, 4), dtype float64
        Pose of the last window frame ``j`` in the query local frame.
    cfg : BackendConfig
        Back-end configuration.
    rng : np.random.Generator
        Explicit random number generator.

    Returns
    -------
    PoseEstimate
        Contains ``T_db_cam_j = T_db_q @ T_local_cam_j``, ``T_db_q``,
        ``inlier_mask``, ``s``, and ``n_inliers``.
    """
    q_pos = g_q.pos
    db_pos = g_db.pos

    T_ransac, inlier_mask, s_ransac = ransac_rigid(q_pos, db_pos, pairs, cfg, rng)
    n_inliers = int(inlier_mask.sum())
    if n_inliers < 3 or not np.isfinite(s_ransac):
        T_db_q = np.eye(4, dtype=np.float64)
        s_final = float("inf")
    else:
        T_db_q, s_final = refine_gauss_newton(
            q_pos, db_pos, pairs, inlier_mask, T_ransac, cfg,
        )

    T_db_cam_j = T_db_q @ np.asarray(T_local_cam_j, dtype=np.float64)
    return PoseEstimate(
        T_db_cam_j=T_db_cam_j,
        T_db_q=T_db_q,
        inlier_mask=inlier_mask,
        s=s_final,
        n_inliers=n_inliers,
    )


# =====================================================================
# Stage B: Pose-graph back-end (matching, odometry, robot-to-vertex)
# =====================================================================

def _so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map ``SO(3) -> so(3)`` returning axis-angle vector (radians).

    Parameters
    ----------
    R : np.ndarray, shape (3, 3), dtype float64

    Returns
    -------
    np.ndarray, shape (3,), dtype float64
    """
    cos_theta = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if theta < 1e-8:
        return 0.5 * vee
    if np.pi - theta < 1e-6:
        eigvals, eigvecs = np.linalg.eigh(R)
        axis = eigvecs[:, int(np.argmax(eigvals.real))].real
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        if np.dot(axis, vee) < 0.0:
            axis = -axis
        return axis * theta
    return (theta / (2.0 * np.sin(theta))) * vee


def pose_graph_optimize(
    g_q: SemanticGraph,
    g_db: SemanticGraph,
    pairs: tuple[np.ndarray, np.ndarray] | np.ndarray,
    inlier_mask: np.ndarray,
    T_db_q_init: np.ndarray,
    cfg: BackendConfig,
) -> tuple[np.ndarray, float]:
    """Optimise query camera poses and vertex positions jointly via pose-graph least squares.

    Combines the three constraint types of X-View Sec. III-E:
      1. **Matching**: ``w_match * (p_v - p_db[d])`` for each inlier pair ``(v, d)``.
      2. **Odometry**: ``SE(3)`` relative pose error between consecutive frames
         ``k_prev -> k_next`` against ``invert(T_local_prev) @ T_local_next``.
      3. **Robot-to-vertex observations**: ``w_obs * (T_k @ centre_cam - p_v)``
         from ``g_q.observations``.

    Parameters
    ----------
    g_q : SemanticGraph
        Query submap graph with recorded ``frame_poses`` and ``observations``.
    g_db : SemanticGraph
        Database graph in world frame.
    pairs : tuple[np.ndarray, np.ndarray] | np.ndarray
        Correspondence pairs ``(q_idx, db_idx)``.
    inlier_mask : np.ndarray, shape (M,), dtype bool
        Inlier mask from RANSAC initialisation.
    T_db_q_init : np.ndarray, shape (4, 4), dtype float64
        Initial rigid alignment from Stage A RANSAC.
    cfg : BackendConfig
        Provides Stage B constraint weights and solver limits.

    Returns
    -------
    T_db_cam_last : np.ndarray, shape (4, 4), dtype float64
        Optimised pose of the last frame in ``g_q`` in the DB frame.
    s : float
        Inlier RMS matching residual (metres) after joint optimisation.

    Paper reference: Sec. III-E (pose-graph global localization).
    """
    mask = np.asarray(inlier_mask, dtype=bool).ravel()
    if int(mask.sum()) < 3:
        return np.eye(4, dtype=np.float64), float("inf")

    frame_poses_local = g_q.frame_poses
    frame_ids = sorted(frame_poses_local.keys())
    if not frame_ids:
        raise ValueError("Stage B requires frame_poses recorded on g_q")

    q_idx, db_idx = _unpack_pairs(pairs)
    in_q = q_idx[mask]
    in_db = db_idx[mask]
    P_db_in = g_db.pos[in_db]  # (K_in, 3)

    N_f = len(frame_ids)
    N_v = g_q.num_vertices
    f_to_slot = {fid: idx for idx, fid in enumerate(frame_ids)}

    # Initial frame poses T_k_0 = T_db_q_init @ T_local_cam(k)
    T0_frames = [T_db_q_init @ frame_poses_local[fid] for fid in frame_ids]
    p0_verts = transform_points(T_db_q_init, g_q.pos)  # (N_v, 3)

    # Precompute odometry deltas between consecutive frames
    odom_deltas = [
        invert(frame_poses_local[frame_ids[i]]) @ frame_poses_local[frame_ids[i + 1]]
        for i in range(N_f - 1)
    ]

    # Filter observations whose frame_idx is recorded
    obs_list = [o for o in g_q.observations if o.frame_idx in f_to_slot]

    n_match = len(in_q)
    n_odom = len(odom_deltas)
    n_obs = len(obs_list)
    n_res = 3 * n_match + 6 * n_odom + 3 * n_obs
    n_vars = 6 * N_f + 3 * N_v

    # Build sparse Jacobian pattern for fast finite-difference evaluation
    sparsity = lil_matrix((n_res, n_vars), dtype=int)
    row = 0
    for qi in in_q.tolist():
        c = 6 * N_f + 3 * qi
        sparsity[row : row + 3, c : c + 3] = 1
        row += 3
    for i in range(n_odom):
        c1 = 6 * i
        c2 = 6 * (i + 1)
        sparsity[row : row + 6, c1 : c1 + 6] = 1
        sparsity[row : row + 6, c2 : c2 + 6] = 1
        row += 6
    for obs in obs_list:
        cf = 6 * f_to_slot[obs.frame_idx]
        cv = 6 * N_f + 3 * obs.vertex_id
        sparsity[row : row + 3, cf : cf + 6] = 1
        sparsity[row : row + 3, cv : cv + 3] = 1
        row += 3

    w_m = cfg.stage_b_w_match
    w_ot = cfg.stage_b_w_odom_trans
    w_or = cfg.stage_b_w_odom_rot
    w_o = cfg.stage_b_w_obs

    def _unpack_state(x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        poses: list[np.ndarray] = []
        for i in range(N_f):
            xi = x[6 * i : 6 * (i + 1)]
            T0 = T0_frames[i]
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = T0[:3, :3] @ _so3_exp(xi[:3])
            T[:3, 3] = T0[:3, 3] + xi[3:]
            poses.append(T)
        verts = x[6 * N_f :].reshape(N_v, 3)
        return poses, verts

    def _residuals(x: np.ndarray) -> np.ndarray:
        poses, verts = _unpack_state(x)
        res = np.empty(n_res, dtype=np.float64)
        idx = 0

        # 1. Matching constraints
        m_err = w_m * (verts[in_q] - P_db_in)
        res[idx : idx + 3 * n_match] = m_err.ravel()
        idx += 3 * n_match

        # 2. Odometry constraints
        for i, dT_odom in enumerate(odom_deltas):
            dT_est = invert(poses[i]) @ poses[i + 1]
            E = invert(dT_odom) @ dT_est
            res[idx : idx + 3] = w_ot * E[:3, 3]
            res[idx + 3 : idx + 6] = w_or * _so3_log(E[:3, :3])
            idx += 6

        # 3. Robot-to-vertex observation constraints
        for obs in obs_list:
            T_k = poses[f_to_slot[obs.frame_idx]]
            pred = T_k[:3, :3] @ obs.centre_cam + T_k[:3, 3]
            res[idx : idx + 3] = w_o * (pred - verts[obs.vertex_id])
            idx += 3

        return res

    x0 = np.zeros(n_vars, dtype=np.float64)
    x0[6 * N_f :] = p0_verts.ravel()

    sol = least_squares(
        _residuals,
        x0,
        method="trf",
        jac_sparsity=sparsity,
        max_nfev=cfg.stage_b_max_nfev,
    )
    opt_poses, opt_verts = _unpack_state(sol.x)

    match_res = np.linalg.norm(opt_verts[in_q] - P_db_in, axis=1)
    s_final = float(np.sqrt(np.mean(match_res ** 2)))
    return opt_poses[-1], s_final


def localize_query_stage_b(
    g_q: SemanticGraph,
    g_db: SemanticGraph,
    pairs: tuple[np.ndarray, np.ndarray] | np.ndarray,
    T_local_cam_j: np.ndarray,
    cfg: BackendConfig,
    rng: np.random.Generator,
) -> PoseEstimate:
    """Run Stage B (RANSAC init + pose-graph optimisation) for one query window.

    Parameters
    ----------
    g_q : SemanticGraph
        Query submap graph in local odometry frame.
    g_db : SemanticGraph
        Database graph in world frame.
    pairs : tuple[np.ndarray, np.ndarray] | np.ndarray
        Candidate correspondences ``(q_idx, db_idx)``.
    T_local_cam_j : np.ndarray, shape (4, 4), dtype float64
        Pose of the last window frame ``j`` in query local frame (used if < 3 inliers).
    cfg : BackendConfig
        Back-end configuration.
    rng : np.random.Generator
        Explicit random number generator.

    Returns
    -------
    PoseEstimate
        Pose estimate from the jointly optimised pose graph.

    Paper reference: Sec. III-E (Stage B pose-graph back-end).
    """
    q_pos = g_q.pos
    db_pos = g_db.pos

    T_ransac, inlier_mask, s_ransac = ransac_rigid(q_pos, db_pos, pairs, cfg, rng)
    n_inliers = int(inlier_mask.sum())
    if n_inliers < 3 or not np.isfinite(s_ransac):
        return PoseEstimate(
            T_db_cam_j=np.asarray(T_local_cam_j, dtype=np.float64).copy(),
            T_db_q=np.eye(4, dtype=np.float64),
            inlier_mask=inlier_mask,
            s=float("inf"),
            n_inliers=n_inliers,
        )

    T_opt_j, s_opt = pose_graph_optimize(
        g_q, g_db, pairs, inlier_mask, T_ransac, cfg,
    )
    return PoseEstimate(
        T_db_cam_j=T_opt_j,
        T_db_q=T_ransac,
        inlier_mask=inlier_mask,
        s=s_opt,
        n_inliers=n_inliers,
    )
