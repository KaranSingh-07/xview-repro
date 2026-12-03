"""
Random-walk graph descriptors for X-View reproduction (Sec. III-C).

For each vertex in a ``SemanticGraph``, generates ``n`` random walks of
length ``m`` storing the visited semantic class IDs (seed vertex class ID
first), optionally forbidding immediate backtracking (except at dead ends)
and deduplicating vertex paths (stopping after ``5 * n`` attempts).  Rows
with fewer than ``n`` valid walks are padded with ``-1``.

Paper reference
---------------
Sec. III-C: Random Walk Graph Descriptors.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xview.graph import SemanticGraph


@dataclass(frozen=True)
class DescriptorConfig:
    """Configuration for random-walk descriptors (from ``configs/default.yaml``).

    Attributes
    ----------
    n_walks : int
        Target number of walks (rows) ``n`` per vertex.
    walk_length : int
        Number of steps (columns) ``m`` per walk, including the seed vertex.
    no_backtrack : bool
        If True, disallow stepping back to the immediately previous vertex
        unless it is the only neighbour (dead end).
    exclude_dup : bool
        If True, keep only distinct vertex-ID paths and stop after
        ``max_attempts_mult * n_walks`` attempts.
    max_attempts_mult : int
        Multiplier ``M`` for maximum attempts ``M * n_walks`` when
        ``exclude_dup=True`` (paper/spec default: 5).
    encode_base : int
        Radix used by ``encode_rows`` to pack class IDs into ``int64`` codes.
    seed : int
        Seed passed explicitly to ``np.random.default_rng``.
    """

    n_walks: int = 200
    walk_length: int = 4
    no_backtrack: bool = True
    exclude_dup: bool = True
    max_attempts_mult: int = 5
    encode_base: int = 128
    seed: int = 42

    @classmethod
    def from_dict(cls, cfg: dict) -> DescriptorConfig:
        """Construct ``DescriptorConfig`` from parsed ``configs/default.yaml`` dict.

        Parameters
        ----------
        cfg : dict
            Top-level YAML dictionary containing ``descriptors``.

        Returns
        -------
        DescriptorConfig
        """
        d = cfg["descriptors"]
        return cls(
            n_walks=int(d["n_walks"]),
            walk_length=int(d["walk_length"]),
            no_backtrack=bool(d["no_backtrack"]),
            exclude_dup=bool(d["exclude_dup"]),
            max_attempts_mult=int(d["max_attempts_mult"]),
            encode_base=int(d["encode_base"]),
            seed=int(d["seed"]),
        )


def _sample_single_walk(
    start: int,
    m: int,
    neighbors: list[list[int]],
    rng: np.random.Generator,
    no_backtrack: bool,
) -> tuple[int, ...] | None:
    """Sample one random walk of ``m`` vertices starting at ``start``.

    Parameters
    ----------
    start : int
        Seed vertex ID.
    m : int
        Walk length (number of vertices in the returned tuple).
    neighbors : list[list[int]]
        Sorted adjacency lists for all vertices.
    rng : np.random.Generator
        Explicit random number generator.
    no_backtrack : bool
        Forbid returning immediately to the previous vertex unless it is
        the only neighbour.

    Returns
    -------
    tuple[int, ...] | None
        Tuple of ``m`` vertex IDs, or ``None`` if ``start`` is isolated and
        ``m > 1``.
    """
    path = [start]
    prev = -1
    cur = start

    for _ in range(1, m):
        nbrs = neighbors[cur]
        deg = len(nbrs)
        if deg == 0:
            return None

        if not no_backtrack or prev == -1 or deg == 1:
            candidates = nbrs
        else:
            candidates = [u for u in nbrs if u != prev]

        nxt = candidates[int(rng.integers(len(candidates)))]
        path.append(nxt)
        prev = cur
        cur = nxt

    return tuple(path)


def random_walk_descriptors(
    graph: SemanticGraph,
    n: int,
    m: int,
    rng: np.random.Generator,
    no_backtrack: bool = True,
    exclude_dup: bool = True,
    max_attempts_mult: int = 5,
) -> np.ndarray:
    """Extract random-walk class-ID descriptors for all vertices of ``graph``.

    Parameters
    ----------
    graph : SemanticGraph
        Input semantic scene graph with ``N`` vertices.
    n : int
        Maximum number of walk rows per vertex.
    m : int
        Walk length (number of visited vertices per row; seed label is col 0).
    rng : np.random.Generator
        Explicit random number generator (never uses global RNG).
    no_backtrack : bool
        If True, do not immediately return to the previous vertex unless it
        is the only neighbour (dead end).
    exclude_dup : bool
        If True, retain only distinct vertex-ID paths and stop after
        ``max_attempts_mult * n`` attempts (default ``5 * n``).
    max_attempts_mult : int
        Attempt multiplier (default ``5``).

    Returns
    -------
    np.ndarray, shape (N, n, m), dtype int8
        Array of class IDs with the seed vertex's class ID in column ``0``.
        Rows beyond the number of valid walks found are padded with ``-1``.

    Paper reference: Sec. III-C (random walk descriptors).
    """
    if n <= 0 or m <= 0:
        raise ValueError(f"n and m must be positive, got n={n}, m={m}")

    N = graph.num_vertices
    desc = np.full((N, n, m), -1, dtype=np.int8)
    if N == 0:
        return desc

    class_ids = graph.class_ids
    if np.any(class_ids < 0) or np.any(class_ids > 127):
        raise ValueError("Vertex class_ids must be in [0, 127] to fit int8 descriptors")
    class_i8 = class_ids.astype(np.int8)
    raw_neighbors = graph.neighbors
    degrees = np.array([len(nbrs) for nbrs in raw_neighbors], dtype=np.int64)

    if m == 1:
        desc[:, 0, 0] = class_i8
        if not exclude_dup:
            desc[:, :, :] = class_i8[:, None, None]
        return desc

    max_attempts = (max_attempts_mult * n) if exclude_dup else n
    active_verts = np.flatnonzero(degrees > 0)
    if active_verts.size == 0:
        return desc

    max_deg = int(degrees.max())
    nbr_pad = np.full((N, max_deg), -1, dtype=np.int64)
    prev_pos_tbl: np.ndarray | None = None
    if no_backtrack and N <= 2048:
        prev_pos_tbl = np.full((N, N), -1, dtype=np.int16)
        for v in active_verts.tolist():
            nbrs_v = raw_neighbors[v]
            d_v = len(nbrs_v)
            nbr_pad[v, :d_v] = nbrs_v
            prev_pos_tbl[v, nbrs_v] = np.arange(d_v, dtype=np.int16)
    else:
        for v in active_verts.tolist():
            nbrs_v = raw_neighbors[v]
            nbr_pad[v, : len(nbrs_v)] = nbrs_v

    # Preserve exact sequential rng.random(max_attempts * (m - 1)) consumption order per active vertex
    n_act = len(active_verts)
    u_all = np.empty((n_act, max_attempts, m - 1), dtype=np.float64)
    stride_u = max_attempts * (m - 1)
    for idx_v in range(n_act):
        u_all[idx_v] = rng.random(stride_u).reshape(max_attempts, m - 1)

    can_pack_i64 = (N ** m) < (1 << 62)
    stride_powers = np.array([N ** (m - 1 - col) for col in range(m)], dtype=np.int64) if can_pack_i64 else None

    # Batch across active vertices to keep working set L3-cache resident
    batch_size = 128
    for b0 in range(0, n_act, batch_size):
        b1 = min(b0 + batch_size, n_act)
        v_batch = active_verts[b0:b1]
        B = len(v_batch)
        u_b = u_all[b0:b1]  # (B, max_attempts, m - 1)

        paths = np.empty((B, max_attempts, m), dtype=np.int64)
        paths[:, :, 0] = v_batch[:, None]

        # Step 1 from seed vertices
        deg0 = degrees[v_batch][:, None]  # (B, 1)
        idx1 = (u_b[:, :, 0] * deg0).astype(np.intp)
        cur = nbr_pad[v_batch[:, None], idx1]  # (B, max_attempts)
        paths[:, :, 1] = cur
        prev = np.broadcast_to(v_batch[:, None], (B, max_attempts)).copy()

        # Steps 2 .. m-1 vectorised across B * max_attempts walks
        dead_any = False
        cur_flat = cur.ravel()
        prev_flat = prev.ravel()
        for step in range(2, m):
            c_deg = degrees[cur_flat]
            if np.any(c_deg == 0):
                dead_any = True
                break
            u_step = u_b[:, :, step - 1].ravel()
            if no_backtrack:
                if prev_pos_tbl is not None:
                    p_pos = prev_pos_tbl[cur_flat, prev_flat]
                    skip_mask = (p_pos >= 0) & (c_deg > 1)
                else:
                    c_nbrs = nbr_pad[cur_flat]
                    eq_mask = c_nbrs == prev_flat[:, None]
                    has_prev = np.any(eq_mask, axis=1)
                    p_pos = np.argmax(eq_mask, axis=1)
                    skip_mask = has_prev & (c_deg > 1)
                eff_deg = c_deg - skip_mask
                k_step = (u_step * eff_deg).astype(np.intp)
                raw_idx = k_step + (skip_mask & (k_step >= p_pos))
            else:
                raw_idx = (u_step * c_deg).astype(np.intp)
            nxt_flat = nbr_pad[cur_flat, raw_idx]
            paths[:, :, step] = nxt_flat.reshape(B, max_attempts)
            prev_flat = cur_flat
            cur_flat = nxt_flat

        if dead_any:
            # Rare directed dead-end fallback: run scalar walk loop for this batch preserving RNG
            for bi, v in enumerate(v_batch.tolist()):
                u_stream = u_b[bi].ravel().tolist()
                u_idx = 0
                seen_s: set[tuple[int, ...]] = set()
                r_idx = 0
                nbrs_v = raw_neighbors[v]
                deg0_s = len(nbrs_v)
                for _ in range(max_attempts):
                    if r_idx >= n:
                        break
                    c_s = nbrs_v[int(u_stream[u_idx] * deg0_s)]
                    u_idx += 1
                    p_s = v
                    p_list = [v, c_s]
                    dead_s = False
                    for _st in range(2, m):
                        cand_s = (
                            [u for u in raw_neighbors[c_s] if u != p_s]
                            if (no_backtrack and len(raw_neighbors[c_s]) > 1)
                            else raw_neighbors[c_s]
                        )
                        if not cand_s:
                            dead_s = True
                            break
                        nx_s = cand_s[int(u_stream[u_idx] * len(cand_s))]
                        u_idx += 1
                        p_list.append(nx_s)
                        p_s = c_s
                        c_s = nx_s
                    if dead_s:
                        break
                    tp = tuple(p_list)
                    if exclude_dup:
                        if tp in seen_s:
                            continue
                        seen_s.add(tp)
                    desc[v, r_idx, :] = class_i8[p_list]
                    r_idx += 1
            continue

        if not exclude_dup:
            desc[v_batch, :, :] = class_i8[paths[:, :n, :]]
            continue

        # Deduplicate rows per vertex preserving first-occurrence order
        if can_pack_i64 and stride_powers is not None:
            packed = np.einsum("bam,m->ba", paths, stride_powers)  # (B, max_attempts)
            for bi, v in enumerate(v_batch.tolist()):
                _, first_idx = np.unique(packed[bi], return_index=True)
                keep = np.sort(first_idx)[:n]
                desc[v, : len(keep), :] = class_i8[paths[bi, keep]]
        else:
            row_bytes = m * paths.dtype.itemsize
            for bi, v in enumerate(v_batch.tolist()):
                pv = np.ascontiguousarray(paths[bi]).view(f"V{row_bytes}").ravel()
                _, first_idx = np.unique(pv, return_index=True)
                keep = np.sort(first_idx)[:n]
                desc[v, : len(keep), :] = class_i8[paths[bi, keep]]

    return desc


def encode_rows(desc: np.ndarray, base: int = 128) -> np.ndarray:
    """Encode each class-ID walk row into a unique ``int64`` code.

    Padded rows (where column ``0`` is ``< 0``, i.e. ``-1``) are encoded
    as ``-1``.  Valid non-padded rows with class IDs in ``[0, base - 1]``
    are mapped bijectively to non-negative ``int64`` integers.

    Parameters
    ----------
    desc : np.ndarray, shape (..., m), dtype int8
        Descriptor array produced by ``random_walk_descriptors``.
    base : int
        Positional encoding radix (default ``128``, sufficient for all
        non-negative ``int8`` class IDs and ``m <= 8`` without overflow).

    Returns
    -------
    np.ndarray, shape desc.shape[:-1], dtype int64
        Encoded walk codes (``-1`` for padded rows).

    Paper reference: Sec. III-C / III-D (walk hashing / row encoding).
    """
    if desc.ndim < 1:
        raise ValueError(f"Expected desc with ndim >= 1, got shape {desc.shape}")

    m = desc.shape[-1]
    if base <= 1:
        raise ValueError(f"base must be > 1, got {base}")
    if base ** m > np.iinfo(np.int64).max:
        raise ValueError(
            f"base**m ({base}^{m}) overflows int64; reduce m or base"
        )

    valid_mask = desc[..., 0] >= 0
    if np.any(valid_mask):
        valid_vals = desc[valid_mask]
        if np.any(valid_vals < 0) or np.any(valid_vals >= base):
            raise ValueError(
                f"Valid row entries must be in [0, {base - 1}]"
            )

    codes = np.zeros(desc.shape[:-1], dtype=np.int64)
    for col in range(m):
        codes = codes * base + desc[..., col].astype(np.int64)

    codes[~valid_mask] = -1
    return codes
