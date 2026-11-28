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
    neighbors = [tuple(nbrs) for nbrs in graph.neighbors]

    # Precompute non-backtracking candidate tuples per (cur, prev) pair
    if no_backtrack:
        no_bt_map: list[dict[int, tuple[int, ...]]] = []
        for cur, nbrs in enumerate(neighbors):
            if len(nbrs) <= 1:
                no_bt_map.append({p: nbrs for p in nbrs})
            else:
                no_bt_map.append({
                    p: tuple(u for u in nbrs if u != p)
                    for p in nbrs
                })
    else:
        no_bt_map = []

    max_attempts = (max_attempts_mult * n) if exclude_dup else n

    for v in range(N):
        nbrs_v = neighbors[v]
        if m > 1 and not nbrs_v:
            continue

        if m == 1:
            desc[v, 0, 0] = class_i8[v]
            if not exclude_dup:
                desc[v, :, 0] = class_i8[v]
            continue

        # Draw batch uniform floats once per vertex to avoid per-step NumPy call overhead
        u_stream = rng.random(max_attempts * (m - 1)).tolist()
        u_idx = 0
        seen: set[tuple[int, ...]] = set()
        row_idx = 0

        for _ in range(max_attempts):
            if row_idx >= n:
                break

            # Step 1 from seed vertex v
            deg0 = len(nbrs_v)
            cur = nbrs_v[int(u_stream[u_idx] * deg0)]
            u_idx += 1
            prev = v
            path = [v, cur]
            dead = False

            for _step in range(2, m):
                cands = no_bt_map[cur][prev] if no_backtrack else neighbors[cur]
                deg = len(cands)
                if deg == 0:
                    dead = True
                    break
                nxt = cands[int(u_stream[u_idx] * deg)]
                u_idx += 1
                path.append(nxt)
                prev = cur
                cur = nxt

            if dead:
                break

            t_path = tuple(path)
            if exclude_dup:
                if t_path in seen:
                    continue
                seen.add(t_path)

            desc[v, row_idx, :] = class_i8[path]
            row_idx += 1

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
