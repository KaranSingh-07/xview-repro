"""
Descriptor indexing and vertex matching for X-View reproduction (Sec. III-D).

Builds an inverted index ``DbIndex`` mapping each valid encoded walk row to
``(db_vertex, count)`` pairs, and matches query vertices against DB vertices
of the **same seed class** using multiset row-intersection similarity::

    score(q, d) = sum_code min(count_q(code), count_db(code)) / n_valid_q

which lies in ``[0, 1]``.  Also provides ``brute_force_match`` producing
identical ``(q_idx, db_idx, score)`` output for verification.

Paper reference
---------------
Sec. III-D: Descriptor Matching.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from xview.descriptors import encode_rows


@dataclass(frozen=True)
class MatchingConfig:
    """Configuration for descriptor matching (from ``configs/default.yaml``).

    Attributes
    ----------
    top_k : int
        Maximum number of DB matches returned per query vertex.
    """

    top_k: int = 5

    @classmethod
    def from_dict(cls, cfg: dict) -> MatchingConfig:
        """Construct ``MatchingConfig`` from parsed ``configs/default.yaml`` dict."""
        return cls(top_k=int(cfg["matching"]["top_k"]))


class DbIndex:
    """Inverted index mapping encoded descriptor rows to ``(db_vertex, count)``.

    Attributes
    ----------
    num_db_vertices : int
        Number of vertices in the database graph.
    encode_base : int
        Radix used to encode rows (must match query encoding).
    """

    def __init__(
        self,
        postings: dict[int, list[tuple[int, int]]],
        num_db_vertices: int,
        encode_base: int = 128,
    ) -> None:
        self._postings = postings
        self.num_db_vertices = num_db_vertices
        self.encode_base = encode_base

    @classmethod
    def build(cls, db_desc: np.ndarray, encode_base: int = 128) -> DbIndex:
        """Build an inverted index once from database descriptors ``db_desc``.

        Parameters
        ----------
        db_desc : np.ndarray, shape (N_db, n, m), dtype int8
            Database random-walk descriptors (padded rows have ``-1``).
        encode_base : int
            Positional radix for ``encode_rows`` (default ``128``).

        Returns
        -------
        DbIndex

        Paper reference: Sec. III-D (database descriptor indexing).
        """
        codes = encode_rows(db_desc, base=encode_base)  # (N_db, n)
        N_db = codes.shape[0]
        postings: dict[int, list[tuple[int, int]]] = defaultdict(list)

        for db_v in range(N_db):
            row_codes = codes[db_v]
            valid = row_codes[row_codes >= 0]
            if valid.size == 0:
                continue
            uniq_codes, counts = np.unique(valid, return_counts=True)
            for code, cnt in zip(uniq_codes.tolist(), counts.tolist()):
                postings[code].append((db_v, cnt))

        return cls(
            postings=dict(postings),
            num_db_vertices=N_db,
            encode_base=encode_base,
        )

    def lookup(self, code: int) -> list[tuple[int, int]]:
        """Return ``[(db_vertex, count), ...]`` for one encoded walk row."""
        return self._postings.get(code, [])

    @property
    def num_unique_codes(self) -> int:
        """Number of distinct encoded walk rows stored in the index."""
        return len(self._postings)


def match(
    query_desc: np.ndarray,
    index: DbIndex,
    db_class_ids: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match query vertex descriptors against ``DbIndex``.

    For each query vertex ``q``, matches only DB vertices with the **same**
    seed class (``db_class_ids[d] == query_seed_class[q]``).  Score is in
    ``[0, 1]``::

        score(q, d) = identical_rows(q, d) / num_valid_query_rows(q)

    where ``identical_rows`` is the multiset intersection
    ``sum_code min(count_q(code), count_db(code))``.  Returns up to ``k``
    top-scoring matches (with ``score > 0``) per query vertex, ordered by
    ``q_idx`` ascending, then ``(-score, db_idx)``.

    Parameters
    ----------
    query_desc : np.ndarray, shape (N_q, n, m), dtype int8
        Query random-walk descriptors.
    index : DbIndex
        Prebuilt database inverted index.
    db_class_ids : np.ndarray, shape (N_db,), dtype int
        Semantic class ID for each database vertex.
    k : int
        Maximum matches to keep per query vertex (``k >= 1``).

    Returns
    -------
    q_idx : np.ndarray, shape (M,), dtype int64
        Matched query vertex indices.
    db_idx : np.ndarray, shape (M,), dtype int64
        Matched database vertex indices.
    score : np.ndarray, shape (M,), dtype float64
        Similarity scores in ``(0, 1]``.

    Paper reference: Sec. III-D (descriptor matching).
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    N_q = query_desc.shape[0]
    if N_q == 0 or index.num_db_vertices == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    q_codes = encode_rows(query_desc, base=index.encode_base)  # (N_q, n)
    db_cls = np.asarray(db_class_ids, dtype=np.int64)

    out_q: list[int] = []
    out_db: list[int] = []
    out_s: list[float] = []

    for q in range(N_q):
        row_codes = q_codes[q]
        valid = row_codes[row_codes >= 0]
        n_valid_q = int(valid.size)
        if n_valid_q == 0:
            continue

        q_seed_cls = int(query_desc[q, 0, 0])
        uniq_codes, q_counts = np.unique(valid, return_counts=True)

        # Accumulate multiset intersection counts per candidate DB vertex
        shared_counts: dict[int, int] = defaultdict(int)
        for code, cnt_q in zip(uniq_codes.tolist(), q_counts.tolist()):
            for db_v, cnt_db in index.lookup(code):
                if int(db_cls[db_v]) == q_seed_cls:
                    shared_counts[db_v] += min(cnt_q, cnt_db)

        if not shared_counts:
            continue

        # Sort by (-shared, db_v) for deterministic tie-breaking
        ranked = sorted(shared_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        for db_v, shared in ranked:
            out_q.append(q)
            out_db.append(db_v)
            out_s.append(shared / float(n_valid_q))

    return (
        np.asarray(out_q, dtype=np.int64),
        np.asarray(out_db, dtype=np.int64),
        np.asarray(out_s, dtype=np.float64),
    )


def brute_force_match(
    query_desc: np.ndarray,
    db_desc: np.ndarray,
    db_class_ids: np.ndarray,
    k: int,
    encode_base: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference brute-force matcher with identical semantics and output to ``match``.

    Directly compares every query vertex's valid walk multiset against every
    same-class database vertex's valid walk multiset without an inverted index.

    Parameters
    ----------
    query_desc : np.ndarray, shape (N_q, n_q, m), dtype int8
        Query random-walk descriptors.
    db_desc : np.ndarray, shape (N_db, n_db, m), dtype int8
        Database random-walk descriptors.
    db_class_ids : np.ndarray, shape (N_db,), dtype int
        Semantic class ID for each database vertex.
    k : int
        Maximum matches to keep per query vertex (``k >= 1``).
    encode_base : int
        Positional radix for ``encode_rows`` (default ``128``).

    Returns
    -------
    q_idx : np.ndarray, shape (M,), dtype int64
    db_idx : np.ndarray, shape (M,), dtype int64
    score : np.ndarray, shape (M,), dtype float64

    Paper reference: Sec. III-D (reference verification for ``match``).
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    N_q = query_desc.shape[0]
    N_db = db_desc.shape[0]
    if N_q == 0 or N_db == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    q_codes = encode_rows(query_desc, base=encode_base)
    db_codes = encode_rows(db_desc, base=encode_base)
    db_cls = np.asarray(db_class_ids, dtype=np.int64)

    # Precompute DB multisets
    db_multisets: list[dict[int, int]] = []
    for d in range(N_db):
        valid_d = db_codes[d][db_codes[d] >= 0]
        if valid_d.size == 0:
            db_multisets.append({})
        else:
            u, c = np.unique(valid_d, return_counts=True)
            db_multisets.append(dict(zip(u.tolist(), c.tolist())))

    out_q: list[int] = []
    out_db: list[int] = []
    out_s: list[float] = []

    for q in range(N_q):
        valid_q = q_codes[q][q_codes[q] >= 0]
        n_valid_q = int(valid_q.size)
        if n_valid_q == 0:
            continue

        q_seed_cls = int(query_desc[q, 0, 0])
        u_q, c_q = np.unique(valid_q, return_counts=True)
        q_ms = list(zip(u_q.tolist(), c_q.tolist()))

        candidates: list[tuple[int, int]] = []
        for d in range(N_db):
            if int(db_cls[d]) != q_seed_cls:
                continue
            d_ms = db_multisets[d]
            if not d_ms:
                continue
            shared = 0
            for code, cnt_q in q_ms:
                cnt_db = d_ms.get(code, 0)
                if cnt_db > 0:
                    shared += min(cnt_q, cnt_db)
            if shared > 0:
                candidates.append((d, shared))

        if not candidates:
            continue

        ranked = sorted(candidates, key=lambda kv: (-kv[1], kv[0]))[:k]
        for db_v, shared in ranked:
            out_q.append(q)
            out_db.append(db_v)
            out_s.append(shared / float(n_valid_q))

    return (
        np.asarray(out_q, dtype=np.int64),
        np.asarray(out_db, dtype=np.int64),
        np.asarray(out_s, dtype=np.float64),
    )
