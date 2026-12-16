"""Explicit mapping from SSM model coordinates into the projection world frame."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import trimesh


@dataclass(frozen=True)
class ModelToProjectionTransform:
    """Uniform scale, proper rotation and translation into projection-world mm.

    The same instance must be used for femur and tibia so their relative
    positioning is preserved. Verification flags are assertions about external
    evidence; this class cannot establish physical calibration by itself.
    """

    scale_to_mm: float
    rotation: Sequence[Sequence[float]]
    translation_mm: Sequence[float] = (0.0, 0.0, 0.0)
    source_units: str = "unknown"
    units_verified: bool = False
    axes_verified: bool = False
    verification_evidence: str = ""

    def __post_init__(self) -> None:
        r = np.asarray(self.rotation, dtype=np.float64)
        t = np.asarray(self.translation_mm, dtype=np.float64)
        if not np.isfinite(self.scale_to_mm) or self.scale_to_mm <= 0:
            raise ValueError("scale_to_mm must be a finite positive value.")
        if r.shape != (3, 3) or not np.all(np.isfinite(r)):
            raise ValueError("rotation must be a finite 3x3 matrix.")
        if t.shape != (3,) or not np.all(np.isfinite(t)):
            raise ValueError("translation_mm must be a finite 3-vector.")
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-6):
            raise ValueError("rotation must be orthonormal; scale is specified separately.")
        if not np.isclose(np.linalg.det(r), 1.0, atol=1e-6):
            raise ValueError("rotation must be right-handed with determinant +1.")

    @property
    def verified_for_physical_projection(self) -> bool:
        return bool(
            self.units_verified
            and self.axes_verified
            and self.verification_evidence.strip()
        )

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
            raise ValueError("points must be a finite (N, 3) coordinate array.")
        return self.scale_to_mm * (pts @ np.asarray(self.rotation, dtype=np.float64).T) + np.asarray(
            self.translation_mm, dtype=np.float64
        )

    def transform_offset(self, offset: Sequence[float]) -> np.ndarray:
        """Map a relative offset with the shared scale/rotation, without origin translation.

        This is the operation required for a paired femur/tibia centroid delta:
        the same world translation must cancel for both bones.
        """
        vector = np.asarray(offset, dtype=np.float64)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError("offset must be a finite 3-vector.")
        return self.scale_to_mm * (np.asarray(self.rotation, dtype=np.float64) @ vector)

    def transform_mesh(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        result = mesh.copy()
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.scale_to_mm * np.asarray(self.rotation, dtype=np.float64)
        matrix[:3, 3] = np.asarray(self.translation_mm, dtype=np.float64)
        result.apply_transform(matrix)
        return result


def transform_from_dict(data: dict) -> ModelToProjectionTransform:
    """Build the explicit shared mapping from JSON-compatible configuration."""
    return ModelToProjectionTransform(
        scale_to_mm=float(data["scale_to_mm"]),
        rotation=data["rotation"],
        translation_mm=data.get("translation_mm", (0.0, 0.0, 0.0)),
        source_units=str(data.get("source_units", "unknown")),
        units_verified=bool(data.get("units_verified", False)),
        axes_verified=bool(data.get("axes_verified", False)),
        verification_evidence=str(data.get("verification_evidence", "")),
    )
