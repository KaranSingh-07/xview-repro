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
from scipy import sparse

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


def _build_sparse_from_codes(
    codes: np.ndarray,
    num_db_vertices: int,
) -> tuple[np.ndarray, int, np.ndarray, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Build unary-expanded CSR matrix ``D_T`` and sorted CSR postings from ``codes``."""
    N_db, n_cols = codes.shape if codes.ndim == 2 and codes.size > 0 else (num_db_vertices, 0)
    if N_db == 0 or n_cols == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_csr = sparse.csr_matrix((0, N_db), dtype=np.int32)
        return empty_i64, 1, empty_i64, empty_csr, np.zeros(1, dtype=np.int64), empty_i32, empty_i32

    dv, _ = np.nonzero(codes >= 0)
    if dv.size == 0:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_csr = sparse.csr_matrix((0, N_db), dtype=np.int32)
        return empty_i64, 1, empty_i64, empty_csr, np.zeros(1, dtype=np.int64), empty_i32, empty_i32

    c_valid = codes[codes >= 0]
    order = np.lexsort((c_valid, dv))
    dv_s = dv[order].astype(np.int32, copy=False)
    c_s = c_valid[order]

    L = len(c_s)
    idx = np.arange(L, dtype=np.int64)
    is_new_pair = np.empty(L, dtype=bool)
    is_new_pair[0] = True
    if L > 1:
        is_new_pair[1:] = (dv_s[1:] != dv_s[:-1]) | (c_s[1:] != c_s[:-1])
    run_starts = np.maximum.accumulate(np.where(is_new_pair, idx, 0))
    occ = idx - run_starts

    # Unique sorted codes + CSR postings for lookup(code)
    u_codes, inv_code = np.unique(c_s, return_inverse=True)
    pair_starts = np.flatnonzero(is_new_pair)
    pair_ends = np.empty(len(pair_starts), dtype=np.int64)
    pair_ends[:-1] = pair_starts[1:]
    pair_ends[-1] = L
    p_cnt_raw = (pair_ends - pair_starts).astype(np.int32)
    p_db_raw = dv_s[pair_starts]
    p_code_raw = inv_code[pair_starts]

    # Sort postings by inv_code (keeping db_v ascending within each code)
    p_ord = np.lexsort((p_db_raw, p_code_raw))
    p_code_s = p_code_raw[p_ord]
    p_db = p_db_raw[p_ord]
    p_cnt = p_cnt_raw[p_ord]
    p_indptr = np.zeros(len(u_codes) + 1, dtype=np.int64)
    np.add.at(p_indptr[1:], p_code_s, 1)
    np.cumsum(p_indptr, out=p_indptr)

    # Unary thermometer expansion: (inv_code, occ) -> exact min(c_q, c_d) via dot product
    occ_stride = int(n_cols) + 1
    exp_keys = inv_code.astype(np.int64) * occ_stride + occ
    u_exp, col_ids = np.unique(exp_keys, return_inverse=True)
    ones = np.ones(L, dtype=np.int32)
    D_T = sparse.csr_matrix((ones, (col_ids, dv_s)), shape=(len(u_exp), N_db), dtype=np.int32)
    D_T.sum_duplicates()
    return u_codes, occ_stride, u_exp, D_T, p_indptr, p_db, p_cnt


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
        *,
        _fast_state: tuple[
            np.ndarray, int, np.ndarray, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray
        ]
        | None = None,
    ) -> None:
        self._postings = postings
        self.num_db_vertices = num_db_vertices
        self.encode_base = encode_base
        if _fast_state is not None:
            (
                self._u_codes,
                self._occ_stride,
                self._u_exp,
                self._D_T,
                self._p_indptr,
                self._p_db,
                self._p_cnt,
            ) = _fast_state
        else:
            # Backwards-compatible construction from arbitrary postings dict
            if postings:
                u_codes = np.array(sorted(postings.keys()), dtype=np.int64)
                p_indptr = np.zeros(len(u_codes) + 1, dtype=np.int64)
                db_list: list[int] = []
                cnt_list: list[int] = []
                row_exp_cols: list[int] = []
                row_exp_dbs: list[int] = []
                max_c = 1
                for ci, code in enumerate(u_codes.tolist()):
                    plist = sorted(postings[code], key=lambda x: x[0])
                    p_indptr[ci + 1] = p_indptr[ci] + len(plist)
                    for dv, cnt in plist:
                        db_list.append(dv)
                        cnt_list.append(cnt)
                        if cnt > max_c:
                            max_c = cnt
                occ_stride = max_c + 1
                for ci, code in enumerate(u_codes.tolist()):
                    for dv, cnt in postings[code]:
                        base_k = ci * occ_stride
                        for t in range(cnt):
                            row_exp_cols.append(base_k + t)
                            row_exp_dbs.append(dv)
                if row_exp_cols:
                    u_exp, col_ids = np.unique(np.array(row_exp_cols, dtype=np.int64), return_inverse=True)
                    D_T = sparse.csr_matrix(
                        (np.ones(len(col_ids), dtype=np.int32), (col_ids, np.array(row_exp_dbs, dtype=np.int32))),
                        shape=(len(u_exp), num_db_vertices),
                        dtype=np.int32,
                    )
                else:
                    u_exp = np.empty(0, dtype=np.int64)
                    D_T = sparse.csr_matrix((0, num_db_vertices), dtype=np.int32)
                self._u_codes = u_codes
                self._occ_stride = occ_stride
                self._u_exp = u_exp
                self._D_T = D_T
                self._p_indptr = p_indptr
                self._p_db = np.asarray(db_list, dtype=np.int32)
                self._p_cnt = np.asarray(cnt_list, dtype=np.int32)
            else:
                self._u_codes = np.empty(0, dtype=np.int64)
                self._occ_stride = 1
                self._u_exp = np.empty(0, dtype=np.int64)
                self._D_T = sparse.csr_matrix((0, num_db_vertices), dtype=np.int32)
                self._p_indptr = np.zeros(1, dtype=np.int64)
                self._p_db = np.empty(0, dtype=np.int32)
                self._p_cnt = np.empty(0, dtype=np.int32)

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
        fast_state = _build_sparse_from_codes(codes, N_db)
        return cls(
            postings={},
            num_db_vertices=N_db,
            encode_base=encode_base,
            _fast_state=fast_state,
        )

    def lookup(self, code: int) -> list[tuple[int, int]]:
        """Return ``[(db_vertex, count), ...]`` for one encoded walk row."""
        if self._postings:
            return self._postings.get(code, [])
        if self._u_codes.size == 0:
            return []
        pos = int(np.searchsorted(self._u_codes, code))
        if pos >= len(self._u_codes) or int(self._u_codes[pos]) != code:
            return []
        s0, s1 = int(self._p_indptr[pos]), int(self._p_indptr[pos + 1])
        return list(zip(self._p_db[s0:s1].tolist(), self._p_cnt[s0:s1].tolist()))

    @property
    def num_unique_codes(self) -> int:
        """Number of distinct encoded walk rows stored in the index."""
        return len(self._postings) if self._postings else int(self._u_codes.size)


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
    N_db = index.num_db_vertices
    if N_q == 0 or N_db == 0 or index._u_exp.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    q_codes = encode_rows(query_desc, base=index.encode_base)  # (N_q, n)
    valid_mask = q_codes >= 0
    n_valid_per_q = np.sum(valid_mask, axis=1)  # (N_q,)
    qv, _ = np.nonzero(valid_mask)
    if qv.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    c_q = q_codes[valid_mask]
    # Keep only query codes that exist in index before lexsort/occ expansion
    u_codes = index._u_codes
    pos_code = np.searchsorted(u_codes, c_q)
    in_bounds = pos_code < len(u_codes)
    matched_code = np.zeros(len(c_q), dtype=bool)
    matched_code[in_bounds] = u_codes[pos_code[in_bounds]] == c_q[in_bounds]
    if not np.any(matched_code):
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    qv_m = qv[matched_code]
    code_idx_m = pos_code[matched_code]
    order = np.lexsort((code_idx_m, qv_m))
    qv_s = qv_m[order]
    ci_s = code_idx_m[order]

    L = len(ci_s)
    idx = np.arange(L, dtype=np.int64)
    is_new = np.empty(L, dtype=bool)
    is_new[0] = True
    if L > 1:
        is_new[1:] = (qv_s[1:] != qv_s[:-1]) | (ci_s[1:] != ci_s[:-1])
    run_starts = np.maximum.accumulate(np.where(is_new, idx, 0))
    occ_q = idx - run_starts

    occ_stride = index._occ_stride
    within_occ = occ_q < occ_stride
    if not np.any(within_occ):
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    qv_s = qv_s[within_occ]
    q_exp_keys = ci_s[within_occ].astype(np.int64) * occ_stride + occ_q[within_occ]

    u_exp = index._u_exp
    pos_exp = np.searchsorted(u_exp, q_exp_keys)
    in_exp = pos_exp < len(u_exp)
    hit_exp = np.zeros(len(q_exp_keys), dtype=bool)
    hit_exp[in_exp] = u_exp[pos_exp[in_exp]] == q_exp_keys[in_exp]
    if not np.any(hit_exp):
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    qv_f = qv_s[hit_exp]
    cols_f = pos_exp[hit_exp]
    Q_csr = sparse.csr_matrix(
        (np.ones(len(qv_f), dtype=np.int32), (qv_f, cols_f)),
        shape=(N_q, len(u_exp)),
        dtype=np.int32,
    )
    # Single C++ sparse SpGEMM gives exact sum_code min(count_q, count_db) for all (q, d)
    sim_csr = Q_csr @ index._D_T  # (N_q, N_db)

    db_cls = np.asarray(db_class_ids, dtype=np.int64)
    q_seed_classes = query_desc[:, 0, 0].astype(np.int64)
    indptr = sim_csr.indptr
    indices = sim_csr.indices
    data = sim_csr.data

    out_q: list[np.ndarray] = []
    out_db: list[np.ndarray] = []
    out_s: list[np.ndarray] = []

    for q in range(N_q):
        n_valid_q = int(n_valid_per_q[q])
        if n_valid_q == 0:
            continue
        p0, p1 = int(indptr[q]), int(indptr[q + 1])
        if p0 == p1:
            continue
        cols_q = indices[p0:p1]
        vals_q = data[p0:p1]
        same = (db_cls[cols_q] == q_seed_classes[q]) & (vals_q > 0)
        if not np.any(same):
            continue
        cols_ok = cols_q[same]
        vals_ok = vals_q[same]
        # Deterministic sort by (-shared, db_v)
        ord_q = np.lexsort((cols_ok, -vals_ok))
        if len(ord_q) > k:
            ord_q = ord_q[:k]
        top_cols = cols_ok[ord_q].astype(np.int64, copy=False)
        top_vals = vals_ok[ord_q] / float(n_valid_q)
        out_q.append(np.full(len(top_cols), q, dtype=np.int64))
        out_db.append(top_cols)
        out_s.append(top_vals)

    if not out_q:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    return np.concatenate(out_q), np.concatenate(out_db), np.concatenate(out_s)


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
