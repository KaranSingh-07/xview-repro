"""
Semantic graph construction for X-View reproduction (Sec. III-B).

Maintains a 3-D semantic scene graph ``SemanticGraph`` with:
  * ``class_ids``  : (N,) int32 array of vertex semantic classes
  * ``pos``        : (N, 3) float64 array of vertex positions (metres, graph frame)
  * ``first_frame``: (N,) int32 array of frame index where vertex was first observed
  * ``neighbors``  : list of sorted neighbour vertex ID lists (undirected edges)
  * ``observations``: per-frame observation records ``(frame_idx, vertex_id, centre_cam)``

Also provides ``build_db_graph`` (world frame) and ``build_query_graph``
(local camera-0 odometry frame, never receiving the DB world frame).

Paper reference
---------------
Sec. III-B: Semantic Graph Extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from xview.blobs import Blob, BlobConfig, ConventionConfig, extract_blobs
from xview.dataset import DatasetAdapter
from xview.geometry import invert, make_convention_matrix, transform_points


@dataclass(frozen=True)
class GraphConfig:
    """Configuration for semantic graph construction (from ``configs/default.yaml``).

    Attributes
    ----------
    merge_dist_m : float
        Maximum Euclidean distance (metres) to merge a new blob into an
        existing vertex of the **same** semantic class.
    edge_radius_m : float
        Maximum Euclidean distance (metres) to add an undirected edge between
        vertices observed in the same frame or consecutive frames.
    """

    merge_dist_m: float = 10.0
    edge_radius_m: float = 20.0

    @classmethod
    def from_dict(cls, cfg: dict) -> GraphConfig:
        """Construct ``GraphConfig`` from parsed ``configs/default.yaml`` dict.

        Parameters
        ----------
        cfg : dict
            Top-level YAML dictionary containing ``graph``.

        Returns
        -------
        GraphConfig
        """
        g = cfg["graph"]
        return cls(
            merge_dist_m=float(g["merge_dist_m"]),
            edge_radius_m=float(g["edge_radius_m"]),
        )


@dataclass(frozen=True)
class Observation:
    """One frame's observation of a graph vertex (stored for Phase 4).

    Attributes
    ----------
    frame_idx : int
        Frame index at which the vertex was observed.
    vertex_id : int
        Index into ``SemanticGraph`` vertex arrays ``[0 .. N-1]``.
    centre_cam : np.ndarray, shape (3,), dtype float64
        Observed blob centre in metres in that frame's standard camera frame.
    """

    frame_idx: int
    vertex_id: int
    centre_cam: np.ndarray


class SemanticGraph:
    """Incremental 3-D semantic scene graph (Sec. III-B).

    Attributes (properties)
    -----------------------
    class_ids : np.ndarray, shape (N,), dtype int32
    pos : np.ndarray, shape (N, 3), dtype float64
    first_frame : np.ndarray, shape (N,), dtype int32
    neighbors : list[list[int]]
        Length N; ``neighbors[u]`` is a sorted list of adjacent vertex IDs.
    observations : list[Observation]
        All per-frame ``(frame_idx, vertex_id, centre_cam)`` records.
    """

    def __init__(self, cfg: GraphConfig) -> None:
        self._cfg = cfg
        self._class_ids: list[int] = []
        self._pos: list[np.ndarray] = []
        self._first_frame: list[int] = []
        self._adj: list[set[int]] = []
        self._observations: list[Observation] = []
        self._prev_frame_vids: list[int] = []
        self._frame_poses: dict[int, np.ndarray] = {}

    # ----- public properties -----

    @property
    def num_vertices(self) -> int:
        """Total number of vertices ``N`` in the graph."""
        return len(self._class_ids)

    @property
    def num_edges(self) -> int:
        """Total number of undirected edges in the graph."""
        return sum(len(nbrs) for nbrs in self._adj) // 2

    @property
    def class_ids(self) -> np.ndarray:
        """Vertex class IDs, shape ``(N,)``, dtype ``int32``."""
        if not self._class_ids:
            return np.empty((0,), dtype=np.int32)
        return np.asarray(self._class_ids, dtype=np.int32)

    @property
    def pos(self) -> np.ndarray:
        """Vertex 3-D positions in metres in graph frame, shape ``(N, 3)``, dtype ``float64``."""
        if not self._pos:
            return np.empty((0, 3), dtype=np.float64)
        return np.vstack(self._pos).astype(np.float64)

    @property
    def first_frame(self) -> np.ndarray:
        """First-observation frame index per vertex, shape ``(N,)``, dtype ``int32``."""
        if not self._first_frame:
            return np.empty((0,), dtype=np.int32)
        return np.asarray(self._first_frame, dtype=np.int32)

    @property
    def neighbors(self) -> list[list[int]]:
        """Sorted adjacency lists per vertex, length ``N``."""
        return [sorted(nbrs) for nbrs in self._adj]

    @property
    def observations(self) -> list[Observation]:
        """List of all ``Observation(frame_idx, vertex_id, centre_cam)`` records."""
        return list(self._observations)

    @property
    def frame_poses(self) -> dict[int, np.ndarray]:
        """Mapping ``frame_idx -> T_ref_cam (4, 4)`` recorded by ``add_frame``."""
        return {k: v.copy() for k, v in self._frame_poses.items()}

    def frame_pose(self, frame_idx: int) -> np.ndarray:
        """Return ``T_ref_cam (4, 4)`` recorded for ``frame_idx``."""
        return self._frame_poses[int(frame_idx)].copy()

    # ----- graph updates -----

    def add_frame(
        self,
        blobs: Sequence[Blob],
        T_ref_cam: np.ndarray,
        frame_idx: int,
    ) -> list[int]:
        """Insert one frame's semantic blobs into the graph.

        Transforms each blob centre into the graph reference frame via
        ``T_ref_cam``, merges with the nearest existing vertex of the **same**
        class within ``cfg.merge_dist_m`` (preserving the first-observation
        position) or allocates a new vertex, adds spatial edges within
        ``cfg.edge_radius_m`` (among current-frame vertices and between
        current-frame and previous-frame vertices), and logs per-frame
        observations.

        Parameters
        ----------
        blobs : Sequence[Blob]
            Blobs extracted in the camera frame.
        T_ref_cam : np.ndarray, shape (4, 4), dtype float64
            Rigid transform mapping camera-frame points into graph frame.
        frame_idx : int
            Integer frame index.

        Returns
        -------
        list[int]
            Unique vertex IDs observed in ``frame_idx`` (preserving order).

        Paper reference: Sec. III-B (temporal merging and spatial edges).
        """
        cur_vids_raw: list[int] = []

        if blobs:
            centres_cam = np.stack([b.centre_cam for b in blobs], axis=0)  # (M, 3)
            centres_ref = transform_points(T_ref_cam, centres_cam)         # (M, 3)

            for blob, p_ref in zip(blobs, centres_ref):
                vid = self._find_or_create_vertex(blob.class_id, p_ref, frame_idx)
                cur_vids_raw.append(vid)
                self._observations.append(
                    Observation(
                        frame_idx=int(frame_idx),
                        vertex_id=vid,
                        centre_cam=blob.centre_cam.astype(np.float64).copy(),
                    )
                )

        # Unique vertex IDs observed in this frame (deterministic order)
        cur_vids = list(dict.fromkeys(cur_vids_raw))

        # Add intra-frame edges and consecutive-frame edges
        self._add_edges_for_frame(cur_vids, self._prev_frame_vids)
        self._prev_frame_vids = cur_vids
        self._frame_poses[int(frame_idx)] = np.asarray(T_ref_cam, dtype=np.float64).copy()
        return cur_vids

    # ----- private helpers -----

    def _find_or_create_vertex(
        self,
        class_id: int,
        p_ref: np.ndarray,
        frame_idx: int,
    ) -> int:
        """Return nearest same-class vertex within ``merge_dist_m`` or create one.

        Parameters
        ----------
        class_id : int
            Semantic class ID.
        p_ref : np.ndarray, shape (3,), dtype float64
            3-D position in metres in the graph frame.
        frame_idx : int
            Current frame index.

        Returns
        -------
        int
            Matched or newly created vertex ID.
        """
        same_cls_ids = [i for i, c in enumerate(self._class_ids) if c == class_id]
        if same_cls_ids:
            existing_pts = np.vstack([self._pos[i] for i in same_cls_ids])  # (K, 3)
            dists = np.linalg.norm(existing_pts - p_ref[None, :], axis=1)   # (K,)
            best_local = int(np.argmin(dists))
            if dists[best_local] <= self._cfg.merge_dist_m:
                # Reuse existing vertex and keep its first-observation position
                return same_cls_ids[best_local]

        vid = len(self._class_ids)
        self._class_ids.append(int(class_id))
        self._pos.append(p_ref.astype(np.float64).copy())
        self._first_frame.append(int(frame_idx))
        self._adj.append(set())
        return vid

    def _add_edge(self, u: int, v: int) -> None:
        """Add an undirected edge ``(u, v)`` if ``u != v``."""
        if u != v:
            self._adj[u].add(v)
            self._adj[v].add(u)

    def _add_edges_for_frame(
        self,
        cur_vids: list[int],
        prev_vids: list[int],
    ) -> None:
        """Connect pairs within ``edge_radius_m`` in ``cur_vids`` and ``cur_vids × prev_vids``."""
        r = self._cfg.edge_radius_m
        n_cur = len(cur_vids)
        if n_cur == 0:
            return

        cur_pos = np.vstack([self._pos[u] for u in cur_vids])  # (n_cur, 3)

        # All pairs within current frame
        if n_cur > 1:
            d_intra = np.linalg.norm(
                cur_pos[:, None, :] - cur_pos[None, :, :], axis=-1
            )
            ii, jj = np.where(np.triu(d_intra <= r, k=1))
            for a, b in zip(ii.tolist(), jj.tolist()):
                self._add_edge(cur_vids[a], cur_vids[b])

        # Pairs between current frame and previous frame
        if prev_vids:
            prev_pos = np.vstack([self._pos[v] for v in prev_vids])  # (n_prev, 3)
            d_cross = np.linalg.norm(
                cur_pos[:, None, :] - prev_pos[None, :, :], axis=-1
            )
            ii, jj = np.where(d_cross <= r)
            for a, b in zip(ii.tolist(), jj.tolist()):
                self._add_edge(cur_vids[a], prev_vids[b])


# =====================================================================
# Sequence graph builders
# =====================================================================

def build_db_graph(
    seq_F: DatasetAdapter,
    conv: ConventionConfig,
    blob_cfg: BlobConfig,
    graph_cfg: GraphConfig,
    frame_ids: Sequence[int] | None = None,
) -> SemanticGraph:
    """Build the global database graph ``G_db`` in the **world frame**.

    Parameters
    ----------
    seq_F : DatasetAdapter
        Database sequence adapter (e.g. ``SynthiaSeq(..., "Omni_F")``).
    conv : ConventionConfig
        Camera convention (``P`` and ``depth_mode``).
    blob_cfg : BlobConfig
        Blob extraction parameters.
    graph_cfg : GraphConfig
        Graph merge/edge parameters.
    frame_ids : Sequence[int] | None
        Optional subset of frame IDs (defaults to all frames in ``seq_F``).

    Returns
    -------
    SemanticGraph
        Database semantic graph in world coordinates (metres).

    Paper reference: Sec. III-B, Sec. IV-A (database map from Omni_F).
    """
    P4 = make_convention_matrix(conv.P)
    K = seq_F.K
    ids = list(frame_ids) if frame_ids is not None else seq_F.frame_ids()

    graph = SemanticGraph(graph_cfg)
    for fid in ids:
        cid, _ = seq_F.labels(fid)
        depth = seq_F.depth_m(fid)
        blobs = extract_blobs(cid, depth, K, conv, blob_cfg)
        T_world_cam = seq_F.pose(fid) @ P4
        graph.add_frame(blobs, T_world_cam, fid)

    return graph


def build_query_graph(
    seq_B: DatasetAdapter,
    j: int,
    window: int,
    conv: ConventionConfig,
    blob_cfg: BlobConfig,
    graph_cfg: GraphConfig,
    precomputed_blobs: dict[int, list[Blob]] | None = None,
) -> SemanticGraph:
    """Build a local query graph ``G_q`` over ``[j - window + 1, ..., j]``.

    The window ends at frame ``j`` (e.g. ``j - 29 .. j`` for ``window=30``)
    so the localisation back-end estimates the pose of frame ``j``.
    Uses **relative odometry only** in the local frame of the first frame
    in the window::

        T_local_cam(k) = invert(T_world_cam(first)) @ T_world_cam(k)

    The query graph never receives the database/world coordinate frame.

    Parameters
    ----------
    seq_B : DatasetAdapter
        Query sequence adapter (e.g. ``SynthiaSeq(..., "Omni_B")``).
    j : int
        Ending frame index of the query window (inclusive).
    window : int
        Number of frames in the query window (covers ``j - window + 1 .. j``).
    conv : ConventionConfig
        Camera convention (``P`` and ``depth_mode``).
    blob_cfg : BlobConfig
        Blob extraction parameters.
    graph_cfg : GraphConfig
        Graph merge/edge parameters.
    precomputed_blobs : dict[int, list[Blob]] | None
        Optional cache of extracted camera-frame blobs keyed by ``frame_id``
        to speed up sliding-window evaluation without altering results.

    Returns
    -------
    SemanticGraph
        Query semantic graph in local coordinates (metres, relative to frame ``first``).

    Paper reference: Sec. III-B, Sec. IV-A (query submap from Omni_B).
    """
    available = set(seq_B.frame_ids())
    start = j - window + 1
    win_ids = [fid for fid in range(start, j + 1) if fid in available]
    if not win_ids:
        raise ValueError(f"No available frames in query window [{start}, {j}]")

    P4 = make_convention_matrix(conv.P)
    K = seq_B.K
    first = win_ids[0]
    T_world_first = seq_B.pose(first) @ P4
    T_local_world = invert(T_world_first)

    graph = SemanticGraph(graph_cfg)
    for fid in win_ids:
        if precomputed_blobs is not None and fid in precomputed_blobs:
            blobs = precomputed_blobs[fid]
        else:
            cid, _ = seq_B.labels(fid)
            depth = seq_B.depth_m(fid)
            blobs = extract_blobs(cid, depth, K, conv, blob_cfg)

        T_world_cam = seq_B.pose(fid) @ P4
        T_local_cam = T_local_world @ T_world_cam
        graph.add_frame(blobs, T_local_cam, fid)

    return graph
