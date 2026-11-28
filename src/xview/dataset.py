"""
Dataset adapters for X-View reproduction.

Provides an abstract base class ``DatasetAdapter`` and a concrete
``SynthiaSeq`` for SYNTHIA sequences with Stereo_Left cameras.

Paper reference
---------------
Sec IV-A: "We use the SYNTHIA dataset … SEQS-04-SUMMER."
"""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# SYNTHIA semantic-class look-up table (see docs/assumptions.md A3)
# ---------------------------------------------------------------------------
SYNTHIA_CLASS_IDS: dict[int, str] = {
    0: "Void",
    1: "Sky",
    2: "Building",
    3: "Road",
    4: "Sidewalk",
    5: "Fence",
    6: "Vegetation",
    7: "Pole",
    8: "Car",
    9: "Traffic sign",
    10: "Pedestrian",
    11: "Bicycle",
    12: "Lanemarking",
    15: "Traffic light",
}

#: The 8 classes kept by X-View (Table I).  Order defines the 0-based index.
KEPT_CLASS_IDS: list[int] = [2, 3, 4, 5, 6, 7, 8, 15]

#: Mapping original SYNTHIA ID → 0-based kept index; unmapped → 255.
CLASS_MAP: np.ndarray = np.full(256, 255, dtype=np.uint8)
for _idx, _cid in enumerate(KEPT_CLASS_IDS):
    CLASS_MAP[_cid] = _idx


def map_classes(class_id: np.ndarray) -> np.ndarray:
    """Map raw SYNTHIA class IDs to the 8 kept X-View classes.

    Parameters
    ----------
    class_id : np.ndarray, shape (H, W), dtype uint8
        Raw SYNTHIA semantic class IDs.

    Returns
    -------
    np.ndarray, shape (H, W), dtype uint8
        Mapped class indices in [0..7]; 255 = void.

    Paper reference: Table I.
    """
    return CLASS_MAP[class_id]


# ===================================================================
# Abstract adapter
# ===================================================================

class DatasetAdapter(abc.ABC):
    """Read-only accessor for one camera of a sequence dataset.

    Every concrete adapter must expose the same interface so that
    down-stream modules never depend on a particular dataset format.
    """

    @abc.abstractmethod
    def frame_ids(self) -> list[int]:
        """Return sorted list of integer frame IDs available."""
        ...

    @abc.abstractmethod
    def depth_m(self, frame_id: int) -> np.ndarray:
        """Return depth in **metres**, shape (H, W), dtype float32.

        Invalid pixels (zero raw depth, sky, beyond max) are ``NaN``.
        """
        ...

    @abc.abstractmethod
    def labels(self, frame_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(class_id, instance_id)``.

        * class_id  : uint8   (H, W)  – raw SYNTHIA class ID
        * instance_id : uint16  (H, W)
        """
        ...

    @abc.abstractmethod
    def pose(self, frame_id: int) -> np.ndarray:
        """Return the **raw** 4×4 camera-to-world matrix, dtype float64.

        This is the unmodified SYNTHIA pose.  The rotation block may have
        det ≈ −1 (mirror); callers must apply the convention fix P.
        """
        ...

    @property
    @abc.abstractmethod
    def K(self) -> np.ndarray:
        """3×3 camera intrinsic matrix, dtype float64."""
        ...


# ===================================================================
# SYNTHIA adapter
# ===================================================================

class SynthiaSeq(DatasetAdapter):
    """Adapter for one camera of a SYNTHIA-SEQS sequence.

    Parameters
    ----------
    root : str | Path
        Path to e.g. ``data/synthia/SYNTHIA-SEQS-04-SUMMER``.
    camera : str
        ``"Omni_F"`` or ``"Omni_B"`` (the two Stereo_Left views used
        by X-View).
    depth_scale : float
        Multiplicative factor to convert raw uint16 to metres.
        Default 0.01 (SYNTHIA stores centimetres).
    max_depth_m : float
        Depths beyond this are set to NaN.  Default 100.0 m.
    """

    def __init__(
        self,
        root: str | Path,
        camera: str,
        depth_scale: float = 0.01,
        max_depth_m: float = 100.0,
    ) -> None:
        self._root = Path(root)
        self._camera = camera
        self._depth_scale = depth_scale
        self._max_depth_m = max_depth_m

        # Pre-compute paths
        self._depth_dir = self._root / "Depth" / "Stereo_Left" / camera
        self._label_dir = self._root / "GT" / "LABELS" / "Stereo_Left" / camera
        self._color_dir = self._root / "GT" / "COLOR" / "Stereo_Left" / camera
        self._pose_dir = self._root / "CameraParams" / "Stereo_Left" / camera

        if not self._depth_dir.is_dir():
            raise FileNotFoundError(
                f"Depth directory not found: {self._depth_dir}"
            )

        # Discover frame IDs from depth directory (canonical)
        self._frame_ids = sorted(
            int(p.stem) for p in self._depth_dir.glob("*.png")
        )

        # Parse intrinsics once
        self._K = self._parse_intrinsics(
            self._root / "CameraParams" / "intrinsics.txt"
        )

    # ----- public interface -----

    def frame_ids(self) -> list[int]:
        """Sorted frame IDs, e.g. [0, 1, …, 900]."""
        return list(self._frame_ids)

    def depth_m(self, frame_id: int) -> np.ndarray:
        """Depth in metres, shape (H, W), dtype float32.  0 → NaN.

        Parameters
        ----------
        frame_id : int

        Returns
        -------
        np.ndarray, shape (760, 1280), dtype float32
        """
        path = self._depth_dir / f"{frame_id:06d}.png"
        # SYNTHIA depth PNGs may be 3-channel (identical channels) or
        # single-channel uint16.  IMREAD_ANYDEPTH yields (H, W) uint16.
        raw = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)  # uint16 (H,W)
        if raw is None:
            raise FileNotFoundError(f"Depth image not found: {path}")
        depth = raw.astype(np.float32) * self._depth_scale
        depth[raw == 0] = np.nan
        depth[depth > self._max_depth_m] = np.nan
        return depth

    def depth_raw(self, frame_id: int) -> np.ndarray:
        """Raw uint16 depth image for diagnostics, shape (H, W).

        Parameters
        ----------
        frame_id : int

        Returns
        -------
        np.ndarray, shape (760, 1280), dtype uint16
        """
        path = self._depth_dir / f"{frame_id:06d}.png"
        raw = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)  # (H,W) uint16
        if raw is None:
            raise FileNotFoundError(f"Depth image not found: {path}")
        return raw

    def labels(self, frame_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (class_id uint8 HxW, instance_id uint16 HxW).

        SYNTHIA label PNGs are 3-channel uint16, stored as RGB on disk.
        OpenCV reads them as BGR:
          - OpenCV ch 2 (= file R) contains the class ID
          - OpenCV ch 1 (= file G) contains the instance ID
          - OpenCV ch 0 (= file B) is unused (all zeros)

        The user specification says "channel 1 = class ID, channel 2 =
        instance ID" using **1-based** indexing in the original file:
          file channel 1 (R) = class ID  → OpenCV channel 2
          file channel 2 (G) = instance  → OpenCV channel 1

        Parameters
        ----------
        frame_id : int

        Returns
        -------
        class_id : np.ndarray, shape (H, W), dtype uint8
        instance_id : np.ndarray, shape (H, W), dtype uint16
        """
        path = self._label_dir / f"{frame_id:06d}.png"
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Label image not found: {path}")
        if img.ndim != 3 or img.shape[2] < 3:
            raise ValueError(
                f"Unexpected label shape {img.shape} for {path}"
            )
        # OpenCV BGR: ch2 = file R = class ID; ch1 = file G = instance
        class_id = img[:, :, 2].astype(np.uint8)
        instance_id = img[:, :, 1].astype(np.uint16)
        return class_id, instance_id

    def color(self, frame_id: int) -> np.ndarray:
        """Color label image (BGR), shape (H, W, 3), dtype uint8.

        Parameters
        ----------
        frame_id : int

        Returns
        -------
        np.ndarray, shape (H, W, 3), dtype uint8
        """
        path = self._color_dir / f"{frame_id:06d}.png"
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Color image not found: {path}")
        return img

    def pose(self, frame_id: int) -> np.ndarray:
        """Raw 4×4 camera-to-world matrix, dtype float64.

        The file contains 16 numbers stored as a row vector.
        Reshape with Fortran (column-major) order to get the 4×4 matrix:
            ``M = vec.reshape(4, 4, order='F')``
        Translation is ``M[:3, 3]``.  The rotation block typically has
        ``det(R) ≈ −1`` (a mirror).

        Parameters
        ----------
        frame_id : int

        Returns
        -------
        np.ndarray, shape (4, 4), dtype float64
        """
        path = self._pose_dir / f"{frame_id:06d}.txt"
        vec = np.loadtxt(path, dtype=np.float64)
        if vec.size != 16:
            raise ValueError(
                f"Expected 16 values in pose file, got {vec.size}: {path}"
            )
        return vec.reshape(4, 4, order="F")

    @property
    def K(self) -> np.ndarray:
        """3×3 intrinsic matrix, dtype float64.

        Built from intrinsics.txt which contains f, cx, cy, baseline.
        We only use f, cx, cy.
        """
        return self._K.copy()

    @property
    def camera(self) -> str:
        """Camera name, e.g. 'Omni_F'."""
        return self._camera

    @property
    def root(self) -> Path:
        """Dataset root path."""
        return self._root

    # ----- private helpers -----

    @staticmethod
    def _parse_intrinsics(path: Path) -> np.ndarray:
        """Parse intrinsics.txt → 3×3 K matrix.

        File format (4 lines): f, cx, cy, baseline.

        Parameters
        ----------
        path : Path

        Returns
        -------
        np.ndarray, shape (3, 3), dtype float64
        """
        lines = path.read_text().strip().split("\n")
        values = [float(line.strip()) for line in lines if line.strip()]
        if len(values) < 3:
            raise ValueError(
                f"intrinsics.txt must have at least 3 values (f, cx, cy), "
                f"got {len(values)}: {path}"
            )
        f, cx, cy = values[0], values[1], values[2]
        K = np.array(
            [[f, 0.0, cx],
             [0.0, f, cy],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return K
