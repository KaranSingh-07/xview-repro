"""
Unit tests for Phase 3: xview.descriptors and xview.matching.

Run with::

    pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from xview.blobs import Blob
from xview.descriptors import encode_rows, random_walk_descriptors
from xview.graph import GraphConfig, SemanticGraph
from xview.matching import DbIndex, brute_force_match, match


# ===================================================================
# Helpers
# ===================================================================

def _build_hand_graph(
    class_ids: list[int],
    edges: list[tuple[int, int]],
) -> SemanticGraph:
    """Construct a SemanticGraph directly with specified vertices and edges."""
    g = SemanticGraph(GraphConfig(merge_dist_m=0.1, edge_radius_m=1000.0))
    T = np.eye(4, dtype=np.float64)
    # Place vertices 1.0 m apart so none merge even with merge_dist_m=0.1
    blobs = [
        Blob(class_id=cid, centre_cam=np.array([float(i), 0.0, 0.0]), area_px=100)
        for i, cid in enumerate(class_ids)
    ]
    # Add vertices without auto-edges by setting edge_radius_m=-1 temporarily
    g._cfg = GraphConfig(merge_dist_m=0.1, edge_radius_m=-1.0)
    g.add_frame(blobs, T, frame_idx=0)
    for u, v in edges:
        g._add_edge(u, v)
    return g


# ===================================================================
# descriptors – random_walk_descriptors & encode_rows
# ===================================================================

class TestDescriptors:
    """Tests for random_walk_descriptors and encode_rows."""

    def test_hand_built_5_vertex_graph_descriptor(self) -> None:
        """Hand-built 5-vertex line graph 0-1-2-3-4 yields exact hand-computed walks.

        Graph: 0 -- 1 -- 2 -- 3 -- 4, classes [2, 3, 4, 5, 6].
        With no_backtrack=True, exclude_dup=True, m=4:
          - From v0: only path is 0->1->2->3 => [2, 3, 4, 5], rest padded -1.
          - From v4: only path is 4->3->2->1 => [6, 5, 4, 3], rest padded -1.
          - From v1: exact 2 paths: 1->0->1->2 => [3, 2, 3, 4] and 1->2->3->4 => [3, 4, 5, 6].
          - From v2: exact 2 paths: 2->1->0->1 => [4, 3, 2, 3] and 2->3->4->3 => [4, 5, 6, 5].
          - From v3: exact 2 paths: 3->4->3->2 => [5, 6, 5, 4] and 3->2->1->0 => [5, 4, 3, 2].
        """
        g = _build_hand_graph(
            class_ids=[2, 3, 4, 5, 6],
            edges=[(0, 1), (1, 2), (2, 3), (3, 4)],
        )
        rng = np.random.default_rng(7)
        n, m = 10, 4
        desc = random_walk_descriptors(
            g, n=n, m=m, rng=rng, no_backtrack=True, exclude_dup=True,
        )

        assert desc.shape == (5, n, m)
        assert desc.dtype == np.int8

        # v0: 1 valid row [2, 3, 4, 5], rows 1..9 padded with -1
        np.testing.assert_array_equal(desc[0, 0], [2, 3, 4, 5])
        assert np.all(desc[0, 1:] == -1)

        # v4: 1 valid row [6, 5, 4, 3], rows 1..9 padded with -1
        np.testing.assert_array_equal(desc[4, 0], [6, 5, 4, 3])
        assert np.all(desc[4, 1:] == -1)

        # v1, v2, v3: exact 2 unique paths each
        v1_rows = {tuple(r.tolist()) for r in desc[1] if r[0] >= 0}
        assert v1_rows == {(3, 2, 3, 4), (3, 4, 5, 6)}
        assert np.all(desc[1, 2:] == -1)

        v2_rows = {tuple(r.tolist()) for r in desc[2] if r[0] >= 0}
        assert v2_rows == {(4, 3, 2, 3), (4, 5, 6, 5)}
        assert np.all(desc[2, 2:] == -1)

        v3_rows = {tuple(r.tolist()) for r in desc[3] if r[0] >= 0}
        assert v3_rows == {(5, 6, 5, 4), (5, 4, 3, 2)}
        assert np.all(desc[3, 2:] == -1)

        # encode_rows checks
        codes = encode_rows(desc)
        assert codes.shape == (5, n)
        assert codes.dtype == np.int64
        assert codes[0, 0] >= 0
        assert np.all(codes[0, 1:] == -1)
        # All distinct class sequences map to distinct codes
        valid_codes = codes[codes >= 0]
        assert len(np.unique(valid_codes)) == 8  # 1 + 2 + 2 + 2 + 1 = 8 distinct walks

    def test_same_seed_same_output(self) -> None:
        """Identical explicit RNG seeds produce identical descriptors and codes."""
        g = _build_hand_graph(
            class_ids=[2, 3, 4, 5, 8],
            edges=[(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 0)],
        )
        d1 = random_walk_descriptors(
            g, n=30, m=4, rng=np.random.default_rng(123), no_backtrack=True, exclude_dup=True,
        )
        d2 = random_walk_descriptors(
            g, n=30, m=4, rng=np.random.default_rng(123), no_backtrack=True, exclude_dup=True,
        )
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(encode_rows(d1), encode_rows(d2))

    def test_no_immediate_return_except_dead_ends(self) -> None:
        """Walks with no_backtrack=True never return to previous vertex unless dead end.

        Graph: triangle 0-1-2-0 plus two dead-end leaves: 3 attached to 2, 4 attached to 0.
        Vertex classes are unique [10, 11, 12, 13, 14]:
          - Degree >= 2 vertices: 0 (deg 3, cls 10), 1 (deg 2, cls 11), 2 (deg 3, cls 12).
          - Dead-end vertices (deg 1): 3 (cls 13), 4 (cls 14).
        So row[t] == row[t-2] is ONLY allowed when row[t-1] is 13 or 14.
        """
        g = _build_hand_graph(
            class_ids=[10, 11, 12, 13, 14],
            edges=[(0, 1), (1, 2), (2, 0), (2, 3), (0, 4)],
        )
        desc_nb = random_walk_descriptors(
            g, n=100, m=8, rng=np.random.default_rng(99), no_backtrack=True, exclude_dup=False,
        )

        saw_dead_end_bounce = False
        for v in range(5):
            for r in range(100):
                row = desc_nb[v, r]
                for t in range(2, 8):
                    if row[t] == row[t - 2]:
                        # Must have bounced off a degree-1 dead end (13 or 14)
                        assert row[t - 1] in (13, 14), (
                            f"Illegal immediate return at degree>=2 vertex class {row[t-1]} "
                            f"in walk {row}"
                        )
                        saw_dead_end_bounce = True
        assert saw_dead_end_bounce, "Expected at least one bounce at a dead-end leaf"

        # With no_backtrack=False, immediate returns occur at degree >= 2 vertices too
        desc_bt = random_walk_descriptors(
            g, n=100, m=8, rng=np.random.default_rng(99), no_backtrack=False, exclude_dup=False,
        )
        saw_non_dead_end_return = False
        for v in range(5):
            for r in range(100):
                row = desc_bt[v, r]
                for t in range(2, 8):
                    if row[t] == row[t - 2] and row[t - 1] in (10, 11, 12):
                        saw_non_dead_end_return = True
        assert saw_non_dead_end_return

    def test_isolated_vertex_all_padded(self) -> None:
        """Isolated vertex with m > 1 produces all -1 rows and -1 codes."""
        g = _build_hand_graph(class_ids=[2, 3], edges=[])
        desc = random_walk_descriptors(
            g, n=10, m=3, rng=np.random.default_rng(0), no_backtrack=True, exclude_dup=True,
        )
        assert np.all(desc == -1)
        assert np.all(encode_rows(desc) == -1)


# ===================================================================
# matching – DbIndex, match, brute_force_match
# ===================================================================

class TestMatching:
    """Tests for DbIndex, match, and brute_force_match."""

    def test_indexed_equals_brute_force(self) -> None:
        """Inverted index match() gives identical output to brute_force_match()."""
        rng = np.random.default_rng(2026)
        N_db, N_q, n, m = 25, 12, 30, 4
        kept = np.array([2, 3, 4, 5, 6, 7, 8, 15], dtype=np.int8)

        # Build synthetic descriptors with shared walk patterns, duplicate rows, and -1 padding
        db_desc = np.full((N_db, n, m), -1, dtype=np.int8)
        db_cls = rng.choice(kept, size=N_db)
        for d in range(N_db):
            n_valid = int(rng.integers(0, n + 1))  # includes 0-walk vertices
            if n_valid > 0:
                db_desc[d, :n_valid, 0] = db_cls[d]
                db_desc[d, :n_valid, 1:] = rng.choice(kept[:4], size=(n_valid, m - 1))

        q_desc = np.full((N_q, n, m), -1, dtype=np.int8)
        q_cls = rng.choice(kept, size=N_q)
        for q in range(N_q):
            n_valid = int(rng.integers(0, n + 1))
            if n_valid > 0:
                q_desc[q, :n_valid, 0] = q_cls[q]
                q_desc[q, :n_valid, 1:] = rng.choice(kept[:4], size=(n_valid, m - 1))

        index = DbIndex.build(db_desc)
        k = 5
        qi_1, di_1, sc_1 = match(q_desc, index, db_cls, k=k)
        qi_2, di_2, sc_2 = brute_force_match(q_desc, db_desc, db_cls, k=k)

        np.testing.assert_array_equal(qi_1, qi_2)
        np.testing.assert_array_equal(di_1, di_2)
        np.testing.assert_allclose(sc_1, sc_2, atol=1e-12)

        # Verify score bounds and same-seed-class invariant
        assert np.all((sc_1 > 0.0) & (sc_1 <= 1.0))
        for q, d in zip(qi_1.tolist(), di_1.tolist()):
            assert q_cls[q] == db_cls[d]

    def test_multiset_score_and_same_class_only(self) -> None:
        """Verify multiset row overlap score in [0, 1] and strict same-class gating."""
        # Query vertex 0 (seed class 2): 4 valid rows: 3x [2,3,4], 1x [2,5,6]
        q_desc = np.full((1, 5, 3), -1, dtype=np.int8)
        q_desc[0, 0] = [2, 3, 4]
        q_desc[0, 1] = [2, 3, 4]
        q_desc[0, 2] = [2, 3, 4]
        q_desc[0, 3] = [2, 5, 6]

        # DB vertex 0 (class 2): 1x [2,3,4], 1x [2,5,6] -> min(3,1)+min(1,1)=2 -> 2/4 = 0.5
        # DB vertex 1 (class 3, different class!): has identical rows -> must NOT match
        # DB vertex 2 (class 2): 3x [2,3,4] -> min(3,3)=3 -> 3/4 = 0.75
        db_desc = np.full((3, 5, 3), -1, dtype=np.int8)
        db_desc[0, 0] = [2, 3, 4]
        db_desc[0, 1] = [2, 5, 6]
        db_desc[1, 0:4] = q_desc[0, 0:4]
        db_desc[2, 0:3] = [2, 3, 4]

        db_cls = np.array([2, 3, 2], dtype=np.int32)
        index = DbIndex.build(db_desc)

        q_idx, db_idx, scores = match(q_desc, index, db_cls, k=5)
        np.testing.assert_array_equal(q_idx, [0, 0])
        np.testing.assert_array_equal(db_idx, [2, 0])
        np.testing.assert_allclose(scores, [0.75, 0.50])

        q2, d2, s2 = brute_force_match(q_desc, db_desc, db_cls, k=5)
        np.testing.assert_array_equal(q_idx, q2)
        np.testing.assert_array_equal(db_idx, d2)
        np.testing.assert_allclose(scores, s2)
