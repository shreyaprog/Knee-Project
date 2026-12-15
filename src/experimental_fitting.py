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
    evidence_masks: Dict[str, np.ndarray]
    optimization_history: list[Dict[str, Any]]
    positioning: Dict[str, Any]
    overlay: np.ndarray
    warnings: list[str]


def extract_matching_features(processed: ProcessedXRay) -> Dict[str, Any]:
    """Combine radiograph edges and bright-region boundaries into bone evidence."""
    edges = np.asarray(processed.edges, dtype=bool)
    if not np.any(edges):
        edges = np.asarray(processed.gradient_magnitude, dtype=np.float32) > 0.20
    if not np.any(edges):
        raise ValueError("The preprocessed image contains no usable boundary or gradient features.")

    intensity = np.asarray(processed.denoised, dtype=np.float32)
    valid = intensity > max(float(np.percentile(intensity, 5)), 0.01)
    if np.count_nonzero(valid) < 16:
        raise ValueError("The preprocessed image does not contain enough non-padding pixels for bone evidence.")
    bright_threshold = float(np.percentile(intensity[valid], 72.0))
    bright = ((intensity >= bright_threshold) & valid).astype(np.uint8)
    bright = cv2.morphologyEx(
        bright, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)
    )
    bright_boundary = cv2.morphologyEx(
        bright, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)
    ).astype(bool)
    evidence = edges | bright_boundary
    ys, xs = np.where(evidence)
    y_min, y_max = int(ys.min()), int(ys.max())
    split = int(round((y_min + y_max) * 0.5))
    regions: Dict[str, Tuple[np.ndarray, np.ndarray, list[int]]] = {}
    for name, lo, hi in (
        ("femur", y_min, split),
        ("tibia", split + 1, y_max),
    ):
        region = np.zeros_like(evidence)
        region[lo : hi + 1, :] = evidence[lo : hi + 1, :]
        if np.count_nonzero(region) < 12:
            raise ValueError(
                f"Could not identify sufficient {name} image evidence; upload a clearer single-view knee radiograph."
            )
        ry, rx = np.where(region)
        regions[name] = (
            region,
            cv2.distanceTransform((~region).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32),
            [int(rx.min()), int(ry.min()), int(rx.max()), int(ry.max())],
        )
    return {
        "edges": evidence,
        "edge_count": int(np.count_nonzero(evidence)),
        "canny_edge_count": int(np.count_nonzero(edges)),
        "bright_boundary_count": int(np.count_nonzero(bright_boundary)),
        "bright_threshold": bright_threshold,
        "joint_split_row": split,
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "regions": regions,
    }


class ArbitraryUnitProjector:
    """Project native SSM geometry with one shared, uncalibrated pixel scale."""

    def __init__(
        self,
        ssm: StatisticalShapeModel,
        image_shape: Tuple[int, int],
        pixels_per_native_unit: float,
    ) -> None:
        self.ssm = ssm
        self.height, self.width = image_shape
        if not np.isfinite(pixels_per_native_unit) or pixels_per_native_unit <= 0:
            raise ValueError("The shared projection scale must be finite and positive.")
        self.pixels_per_native_unit = float(pixels_per_native_unit)

    def _native_vertices(self, standardized_coefficients: np.ndarray) -> np.ndarray:
        stds = np.sqrt(np.maximum(self.ssm.eigenvalues[: len(standardized_coefficients)], 1e-12))
        return self.ssm.synthesize_vertices(standardized_coefficients * stds, clamp=True)

    def vertices(self, coefficients: np.ndarray, pose: np.ndarray) -> np.ndarray:
        mesh_vertices = self._native_vertices(coefficients)
        local = mesh_vertices - mesh_vertices.mean(axis=0)
        rotated = Rotation.from_euler("xyz", pose[2:5], degrees=False).apply(local)
        u = self.width * (0.5 + pose[0]) + rotated[:, 0] * self.pixels_per_native_unit
        v = self.height * (0.5 + pose[1]) - rotated[:, 2] * self.pixels_per_native_unit
        return np.column_stack([u, v])

    def mesh(self, coefficients: np.ndarray, pose: np.ndarray) -> Any:
        """Synthesize a mesh from fitted SSM parameters and arbitrary pose."""
        import trimesh

        vertices = self._native_vertices(coefficients)
        center = vertices.mean(axis=0)
        rotated = Rotation.from_euler("xyz", pose[2:5], degrees=False).apply(vertices - center)
        rotated += np.array(
            [
                pose[0] * self.width / self.pixels_per_native_unit,
                0.0,
                -pose[1] * self.height / self.pixels_per_native_unit,
            ]
        )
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
) -> Tuple[float, Dict[str, float]]:
    idx = 0
    bone_losses: Dict[str, float] = {}
    for name in names:
        projector = projectors[name]
        k = modes[name]
        pose = theta[idx : idx + 5]
        idx += 5
        coeffs = theta[idx : idx + k]
        idx += k
        target_edges, target_distance, _ = regions[name]
        model_edges = _boundary(projector.mask(coeffs, pose))
        prior = 0.01 * float(np.mean(coeffs * coeffs)) + 0.0005 * float(np.sum(pose[2:5] ** 2))
        if not np.any(model_edges):
            bone_losses[name] = 10.0 + prior
            continue
        model_distance = cv2.distanceTransform((~model_edges).astype(np.uint8), cv2.DIST_L2, 3)
        diag = max(np.hypot(*target_edges.shape), 1.0)
        forward = float(np.mean(target_distance[model_edges])) / diag
        backward = float(np.mean(model_distance[target_edges])) / diag
        bone_losses[name] = 0.65 * forward + 0.35 * backward + prior
    return float(np.mean(list(bone_losses.values()))), bone_losses


def _resolve_depth_intersection(meshes: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the smallest depth-only shift that removes mesh collision.

    Depth is unobservable in a single projection. This is an explicitly estimated
    visualization placement, not an anatomical or physical calibration.
    """
    if not {"femur", "tibia"}.issubset(meshes):
        return {
            "status": "not_applicable",
            "method": "single bone selected",
            "verified": False,
        }

    import pyvista as pv
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    femur, tibia = meshes["femur"], meshes["tibia"]

    def as_polydata(mesh: Any) -> Any:
        faces = np.asarray(mesh.faces, dtype=np.int64)
        cells = np.column_stack((np.full(len(faces), 3, dtype=np.int64), faces)).ravel()
        return pv.PolyData(np.asarray(mesh.vertices), cells).triangulate()

    femur_poly = as_polydata(femur)
    tibia_poly = as_polydata(tibia)

    def geometry_summary() -> Dict[str, Any]:
        distance_filter = vtk.vtkDistancePolyDataFilter()
        distance_filter.SetInputData(0, femur_poly)
        distance_filter.SetInputData(1, tibia_poly)
        distance_filter.ComputeSecondDistanceOn()
        distance_filter.SignedDistanceOff()
        distance_filter.Update()
        femur_distances = vtk_to_numpy(
            distance_filter.GetOutput(0).GetPointData().GetScalars()
        )
        tibia_distances = vtk_to_numpy(
            distance_filter.GetOutput(1).GetPointData().GetScalars()
        )
        bounds_f = np.asarray(femur_poly.bounds, dtype=np.float64).reshape(3, 2)
        bounds_t = np.asarray(tibia_poly.bounds, dtype=np.float64).reshape(3, 2)
        overlap = np.maximum(
            0.0,
            np.minimum(bounds_f[:, 1], bounds_t[:, 1])
            - np.maximum(bounds_f[:, 0], bounds_t[:, 0]),
        )
        return {
            "coordinate_units": "unknown model-native units",
            "centroid_delta_femur_minus_tibia_native_units": (
                np.mean(femur.vertices, axis=0) - np.mean(tibia.vertices, axis=0)
            ).tolist(),
            "bounding_box_overlap_extent_native_units": overlap.tolist(),
            "femur_vertex_to_tibia_surface_distance_native_units": {
                "min": float(np.min(femur_distances)),
                "mean": float(np.mean(femur_distances)),
            },
            "tibia_vertex_to_femur_surface_distance_native_units": {
                "min": float(np.min(tibia_distances)),
                "mean": float(np.mean(tibia_distances)),
            },
            "distance_method": "VTK nearest opposite-surface distance at each mesh vertex; not a continuous surface minimum",
        }

    def collides(offset_y: float) -> bool:
        translated = tibia_poly.copy(deep=True)
        translated.translate((0.0, float(offset_y), 0.0), inplace=True)
        collision = vtk.vtkCollisionDetectionFilter()
        collision.SetInputData(0, femur_poly)
        collision.SetInputData(1, translated)
        first = vtk.vtkMatrix4x4()
        second = vtk.vtkMatrix4x4()
        first.Identity()
        second.Identity()
        collision.SetMatrix(0, first)
        collision.SetMatrix(1, second)
        collision.SetBoxTolerance(0.0)
        collision.SetCellTolerance(0.0)
        collision.SetNumberOfCellsPerNode(2)
        collision.SetCollisionModeToFirstContact()
        collision.Update()
        return collision.GetNumberOfContacts() > 0

    collision_before = collides(0.0)
    if not collision_before:
        return {
            "status": "clear",
            "method": "VTK triangle collision check; no depth offset required",
            "verified": False,
            "depth_axis": "y (assumed projection-depth axis)",
            "depth_offset_native_units": 0.0,
            "collision_before": False,
            "collision_after": False,
            "mesh_pair_geometry": geometry_summary(),
        }

    candidates: list[float] = []
    femur_y_min, femur_y_max = femur_poly.bounds[2:4]
    tibia_y_min, tibia_y_max = tibia_poly.bounds[2:4]
    for sign, high in (
        (-1.0, femur_y_min - tibia_y_max),
        (1.0, femur_y_max - tibia_y_min),
    ):
        high = abs(float(high)) + 1e-6
        low = 0.0
        if collides(sign * high):
            continue
        for _ in range(12):
            middle = 0.5 * (low + high)
            if collides(sign * middle):
                low = middle
            else:
                high = middle
        candidates.append(sign * high)
    if not candidates:
        raise ValueError(
            "Femur and tibia surfaces intersect, and no collision-free depth placement was found."
        )

    offset = min(candidates, key=abs)
    tibia.apply_translation((0.0, offset, 0.0))
    if collides(offset):
        raise RuntimeError("The final femur-tibia collision check did not clear the intersection.")
    return {
        "status": "clear_after_estimated_depth_shift",
        "method": "minimum-magnitude depth translation verified by VTK triangle collision check",
        "verified": False,
        "depth_axis": "y (assumed projection-depth axis)",
        "depth_offset_native_units": float(offset),
        "collision_before": True,
        "collision_after": False,
        "physical_scale_known": False,
        "mesh_pair_geometry": geometry_summary(),
    }


def fit_single_view(
    processed: ProcessedXRay,
    ssms: Mapping[str, StatisticalShapeModel],
    max_iter: int = 18,
    resolve_intersections: bool = True,
) -> ExperimentalFitResult:
    """Fit femur/tibia normalized pose and PCA coefficients to one X-ray edge map."""
    features = extract_matching_features(processed)
    names = [name for name in ("femur", "tibia") if name in ssms]
    if not names:
        raise ValueError("At least one SSM is required for experimental fitting.")
    h, w = processed.preprocessed.shape
    scales = []
    for name in names:
        image_bbox = features["regions"][name][2]
        model_extent_z = float(np.ptp(ssms[name].get_mean_vertices()[:, 2]))
        image_extent_y = max(image_bbox[3] - image_bbox[1] + 1, 1)
        scales.append(image_extent_y / max(model_extent_z, 1e-6))
    pixels_per_native_unit = float(np.median(scales))
    if not np.isfinite(pixels_per_native_unit) or pixels_per_native_unit <= 0:
        raise ValueError("Could not estimate a shared projection scale from the bone evidence.")
    projectors = {
        name: ArbitraryUnitProjector(ssms[name], processed.preprocessed.shape, pixels_per_native_unit)
        for name in names
    }
    modes = {name: min(3, ssms[name].num_modes) for name in names}
    x0: list[float] = []
    bounds: list[Tuple[float, float]] = []
    for name in names:
        region_bbox = features["regions"][name][2]
        x0_center = ((region_bbox[0] + region_bbox[2]) * 0.5 / max(w, 1)) - 0.5
        y0_center = ((region_bbox[1] + region_bbox[3]) * 0.5 / max(h, 1)) - 0.5
        x0.extend(
            [
                float(np.clip(x0_center, -0.35, 0.35)),
                float(np.clip(y0_center, -0.35, 0.35)),
                0.0,
                0.0,
                0.0,
            ]
        )
        bounds.extend([(-0.42, 0.42), (-0.42, 0.42), (-0.65, 0.65), (-0.45, 0.45), (-0.45, 0.45)])
        x0.extend([0.0] * modes[name])
        bounds.extend([(-3.0, 3.0)] * modes[name])
    regions = features["regions"]
    optimization_history: list[Dict[str, Any]] = []

    def objective(theta: np.ndarray) -> float:
        total, by_bone = _objective(theta, projectors, names, regions, modes)
        optimization_history.append(
            {
                "eval": len(optimization_history) + 1,
                "total_loss": total,
                **{f"{name}_loss": loss for name, loss in by_bone.items()},
            }
        )
        return total

    initial, initial_bone_losses = _objective(
        np.asarray(x0, dtype=np.float64), projectors, names, regions, modes
    )
    result = minimize(
        objective,
        np.asarray(x0, dtype=np.float64),
        method="Powell",
        bounds=bounds,
        options={"maxiter": int(max_iter), "xtol": 0.01, "ftol": 1e-5, "disp": False},
    )
    if not np.isfinite(result.fun):
        raise RuntimeError("Experimental image-space fitting produced a non-finite objective.")
    if float(result.fun) >= initial - 1e-7:
        raise ValueError("Image-conditioned fitting did not improve agreement with the image evidence.")
    theta = np.asarray(result.x, dtype=np.float64)
    meshes: Dict[str, Any] = {}
    parameters: Dict[str, Dict[str, Any]] = {}
    initial_parameters: Dict[str, Dict[str, Any]] = {}
    projected_boundaries: Dict[str, np.ndarray] = {}
    evidence_masks: Dict[str, np.ndarray] = {}
    _, final_bone_losses = _objective(theta, projectors, names, regions, modes)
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
        evidence_masks[name] = regions[name][0]
        stds = np.sqrt(np.maximum(ssms[name].eigenvalues[:k], 1e-12))
        parameters[name] = {
            "image_translation_fraction": pose[:2].tolist(),
            "rotation_radians": pose[2:].tolist(),
            "pca_coefficients_standardized": coeffs.tolist(),
            "pca_coefficients_native": (coeffs * stds).tolist(),
            "initial_objective": float(initial_bone_losses[name]),
            "final_objective": float(final_bone_losses[name]),
            "objective_improvement": float(initial_bone_losses[name] - final_bone_losses[name]),
            "iterations": int(getattr(result, "nit", 0)),
            "converged": bool(result.success),
            "num_modes_optimized": k,
        }
        initial_parameters[name] = {
            "image_translation_fraction": initial_pose[:2].tolist(),
            "rotation_radians": initial_pose[2:].tolist(),
            "pca_coefficients_standardized": initial_coeffs.tolist(),
            "pca_coefficients_native": (initial_coeffs * stds).tolist(),
            "num_modes_optimized": k,
        }
    positioning = (
        _resolve_depth_intersection(meshes)
        if resolve_intersections
        else {"status": "not_checked", "verified": False}
    )
    overlay = cv2.cvtColor(np.clip(processed.preprocessed * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    overlay[features["edges"]] = (255, 235, 50)
    colors = {"femur": (235, 80, 70), "tibia": (70, 145, 245)}
    for name in names:
        overlay[projected_boundaries[name]] = colors.get(name, (70, 145, 245))
    return ExperimentalFitResult(
        meshes=meshes,
        parameters=parameters,
        initial_parameters=initial_parameters,
        initial_objective=float(initial),
        final_objective=float(result.fun),
        iterations=int(getattr(result, "nit", 0)),
        evaluations=int(getattr(result, "nfev", 0)),
        converged=bool(result.success),
        image_features={
            "edge_count": features["edge_count"],
            "canny_edge_count": features["canny_edge_count"],
            "bright_boundary_count": features["bright_boundary_count"],
            "bright_threshold": features["bright_threshold"],
            "joint_split_row": features["joint_split_row"],
            "bbox": features["bbox"],
            "bone_regions": {name: regions[name][2] for name in names},
            "bone_evidence_counts": {name: int(np.count_nonzero(regions[name][0])) for name in names},
            "pixels_per_native_unit": pixels_per_native_unit,
            "feature_method": "Canny/gradient edges combined with bright-region boundaries; vertical femur/tibia partition is heuristic",
        },
        evidence_masks=evidence_masks,
        optimization_history=optimization_history,
        positioning=positioning,
        overlay=overlay,
        warnings=[
            "Single-view uncalibrated arbitrary-unit fit; depth and out-of-plane anatomy are ambiguous.",
            "SSM coefficients are image-conditioned candidates, not patient-specific validated anatomy.",
            "Femur/tibia evidence uses a vertical image partition; it is a heuristic, not anatomical segmentation.",
            "A depth shift used to clear detected mesh collision is an unverified visualization estimate.",
        ],
    )
