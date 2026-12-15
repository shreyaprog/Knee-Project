"""Image-conditioned, explicitly uncalibrated single-view SSM fitting.

This module intentionally does not use :mod:`src.drr`.  DRR rendering in this
project models millimetre geometry and attenuation, while this experiment has
no physical calibration.  Instead, SSM vertices are normalized to a fixed
per-model unit frame and compared with the preprocessed image in pixel space.
The result is an image-conditioned candidate, not a physical reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from src.image_processing import ProcessedXRay
from src.ssm import StatisticalShapeModel


@dataclass
class ExperimentalFitResult:
    meshes: Dict[str, Any]
    parameters: Dict[str, Dict[str, Any]]
    initial_parameters: Dict[str, Dict[str, Any]]
    initial_objective: float
    final_objective: float
    iterations: int
    evaluations: int
    converged: bool
    image_features: Dict[str, Any]
    overlay: np.ndarray
    warnings: list[str]


def extract_matching_features(processed: ProcessedXRay) -> Dict[str, Any]:
    """Return image-space boundary features already computed by preprocessing."""
    edges = np.asarray(processed.edges, dtype=bool)
    if not np.any(edges):
        edges = np.asarray(processed.gradient_magnitude, dtype=np.float32) > 0.20
    if not np.any(edges):
        raise ValueError("The preprocessed image contains no usable boundary or gradient features.")
    distance = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    ys, xs = np.where(edges)
    y_min, y_max = int(ys.min()), int(ys.max())
    split = int(round((y_min + y_max) * 0.5))
    overlap = max(3, int(round((y_max - y_min) * 0.10)))
    regions: Dict[str, Tuple[np.ndarray, np.ndarray, list[int]]] = {}
    for name, lo, hi in (
        ("femur", y_min, min(y_max, split + overlap)),
        ("tibia", max(y_min, split - overlap), y_max),
    ):
        region = edges.copy()
        region[:lo, :] = False
        region[hi + 1 :, :] = False
        if np.count_nonzero(region) < 8:
            region = edges.copy()
        ry, rx = np.where(region)
        regions[name] = (
            region,
            cv2.distanceTransform((~region).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32),
            [int(rx.min()), int(ry.min()), int(rx.max()), int(ry.max())],
        )
    return {
        "edges": edges,
        "distance_transform": distance,
        "edge_count": int(np.count_nonzero(edges)),
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "regions": regions,
    }


class ArbitraryUnitProjector:
    """Project SSM geometry into pixels using a fixed normalized unit frame."""

    def __init__(self, ssm: StatisticalShapeModel, image_shape: Tuple[int, int]) -> None:
        self.ssm = ssm
        self.height, self.width = image_shape
        mean = ssm.get_mean_vertices()
        self.centroid = mean.mean(axis=0)
        centered = mean - self.centroid
        extent = np.ptp(centered[:, [0, 2]], axis=0)
        self.extent_x = max(float(extent[0]), 1e-6)
        self.extent_z = max(float(extent[1]), 1e-6)
        self.pixel_scale = 0.62 * min(self.width, self.height)

    def vertices(self, coefficients: np.ndarray, pose: np.ndarray) -> np.ndarray:
        mesh_vertices = self.ssm.synthesize_vertices(coefficients, clamp=True)
        local = mesh_vertices - mesh_vertices.mean(axis=0)
        local = local / np.array([self.extent_x, max(np.ptp(local[:, 1]), 1e-6), self.extent_z])
        rotated = Rotation.from_euler("xyz", pose[2:5], degrees=False).apply(local)
        # pose[0:2] are pixel-fraction translations; depth translation is intentionally absent.
        u = self.width * (0.5 + pose[0]) + rotated[:, 0] * self.pixel_scale
        v = self.height * (0.5 + pose[1]) - rotated[:, 2] * self.pixel_scale
        return np.column_stack([u, v])

    def mesh(self, coefficients: np.ndarray, pose: np.ndarray) -> Any:
        """Synthesize a mesh from fitted SSM parameters and arbitrary pose."""
        import trimesh

        vertices = self.ssm.synthesize_vertices(coefficients, clamp=True)
        center = vertices.mean(axis=0)
        rotated = Rotation.from_euler("xyz", pose[2:5], degrees=False).apply(vertices - center) + center
        # Preserve a coherent candidate 3-D pose without interpreting values as mm.
        rotated = rotated + np.array([pose[0] * self.extent_x, 0.0, -pose[1] * self.extent_z])
        return trimesh.Trimesh(vertices=rotated, faces=self.ssm.reference_faces.copy(), process=False)

    def mask(self, coefficients: np.ndarray, pose: np.ndarray) -> np.ndarray:
        projected = np.rint(self.vertices(coefficients, pose)).astype(np.int32)
        valid = (
            (projected[:, 0] >= -self.width)
            & (projected[:, 0] <= 2 * self.width)
            & (projected[:, 1] >= -self.height)
            & (projected[:, 1] <= 2 * self.height)
        )
        points = projected[valid]
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        if len(points) >= 3:
            hull = cv2.convexHull(points.reshape(-1, 1, 2))
            cv2.fillConvexPoly(mask, hull, 1)
        return mask.astype(bool)


def _boundary(mask: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)


def _objective(
    theta: np.ndarray,
    projectors: Mapping[str, ArbitraryUnitProjector],
    names: Sequence[str],
    regions: Mapping[str, Tuple[np.ndarray, np.ndarray, list[int]]],
    modes: Mapping[str, int],
) -> float:
    idx = 0
    prior = 0.0
    region_losses: list[float] = []
    for name in names:
        projector = projectors[name]
        k = modes[name]
        pose = theta[idx : idx + 5]
        idx += 5
        coeffs = theta[idx : idx + k]
        idx += k
        target_edges, target_distance, _ = regions[name]
        model_edges = _boundary(projector.mask(coeffs, pose))
        # Keep the SSM prior weak enough that image evidence can move coefficients;
        # it only prevents an optimizer from preferring extreme modes on noisy edges.
        prior += 0.00005 * float(np.mean(coeffs * coeffs)) + 0.0005 * float(np.sum(pose[2:5] ** 2))
        if not np.any(model_edges):
            region_losses.append(10.0)
            continue
        model_distance = cv2.distanceTransform((~model_edges).astype(np.uint8), cv2.DIST_L2, 3)
        diag = max(np.hypot(*target_edges.shape), 1.0)
        forward = float(np.mean(target_distance[model_edges])) / diag
        backward = float(np.mean(model_distance[target_edges])) / diag
        region_losses.append(0.65 * forward + 0.35 * backward)
    # Each bone is compared to its own image-space region rather than the whole X-ray.
    return float(np.mean(region_losses) + prior)


def fit_single_view(
    processed: ProcessedXRay,
    ssms: Mapping[str, StatisticalShapeModel],
    max_iter: int = 18,
) -> ExperimentalFitResult:
    """Fit femur/tibia normalized pose and PCA coefficients to one X-ray edge map."""
    features = extract_matching_features(processed)
    names = [name for name in ("femur", "tibia") if name in ssms]
    if not names:
        raise ValueError("At least one SSM is required for experimental fitting.")
    projectors = {name: ArbitraryUnitProjector(ssms[name], processed.preprocessed.shape) for name in names}
    modes = {name: min(3, ssms[name].num_modes) for name in names}
    h, w = processed.preprocessed.shape
    x0: list[float] = []
    bounds: list[Tuple[float, float]] = []
    for name in names:
        region_bbox = features["regions"][name][2]
        region_center_fraction = ((region_bbox[1] + region_bbox[3]) * 0.5 / max(h, 1)) - 0.5
        y0 = float(np.clip(region_center_fraction, -0.35, 0.35))
        x0.extend([0.0, y0, 0.0, 0.0, 0.0])
        bounds.extend([(-0.42, 0.42), (-0.42, 0.42), (-0.65, 0.65), (-0.45, 0.45), (-0.45, 0.45)])
        x0.extend([0.0] * modes[name])
        bounds.extend([(-3.0, 3.0)] * modes[name])
    regions = features["regions"]
    objective = lambda theta: _objective(theta, projectors, names, regions, modes)
    initial = float(objective(np.asarray(x0, dtype=np.float64)))
    result = minimize(
        objective,
        np.asarray(x0, dtype=np.float64),
        method="Powell",
        bounds=bounds,
        options={"maxiter": int(max_iter), "xtol": 0.015, "ftol": 1e-4, "disp": False},
    )
    if not np.isfinite(result.fun):
        raise RuntimeError("Experimental image-space fitting produced a non-finite objective.")
    theta = np.asarray(result.x, dtype=np.float64)
    meshes: Dict[str, Any] = {}
    parameters: Dict[str, Dict[str, Any]] = {}
    initial_parameters: Dict[str, Dict[str, Any]] = {}
    projected_boundaries: Dict[str, np.ndarray] = {}
    idx = 0
    for name in names:
        initial_pose = np.asarray(x0[idx : idx + 5], dtype=np.float64)
        pose = theta[idx : idx + 5]
        idx += 5
        k = modes[name]
        initial_coeffs = np.asarray(x0[idx : idx + k], dtype=np.float64)
        coeffs = theta[idx : idx + k]
        idx += k
        meshes[name] = projectors[name].mesh(coeffs, pose)
        projected_boundaries[name] = _boundary(projectors[name].mask(coeffs, pose))
        parameters[name] = {
            "image_translation_fraction": pose[:2].tolist(),
            "rotation_radians": pose[2:].tolist(),
            "pca_coefficients": coeffs.tolist(),
            "num_modes_optimized": k,
        }
        initial_parameters[name] = {
            "image_translation_fraction": initial_pose[:2].tolist(),
            "rotation_radians": initial_pose[2:].tolist(),
            "pca_coefficients": initial_coeffs.tolist(),
            "num_modes_optimized": k,
        }
    overlay = cv2.cvtColor(np.clip(processed.preprocessed * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    overlay[features["edges"]] = (255, 235, 50)  # observed image boundaries
    overlay[projected_boundaries["femur"]] = (235, 80, 70)
    overlay[projected_boundaries["tibia"]] = (70, 145, 245)
    return ExperimentalFitResult(
        meshes=meshes,
        parameters=parameters,
        initial_parameters=initial_parameters,
        initial_objective=initial,
        final_objective=float(result.fun),
        iterations=int(getattr(result, "nit", 0)),
        evaluations=int(getattr(result, "nfev", 0)),
        converged=bool(result.success),
        image_features={
            "edge_count": features["edge_count"],
            "bbox": features["bbox"],
            "bone_regions": {name: regions[name][2] for name in names},
        },
        overlay=overlay,
        warnings=[
            "Single-view uncalibrated arbitrary-unit fit; depth and out-of-plane anatomy are ambiguous.",
            "SSM coefficients are image-conditioned candidates, not patient-specific validated anatomy.",
        ],
    )
