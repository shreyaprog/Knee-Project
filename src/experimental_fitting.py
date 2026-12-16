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
    """Partition the existing edge map at its strongest central joint valley.

    This consumes ``ProcessedXRay.edges`` exactly as produced by the existing
    preprocessing/edge-extraction pipeline. It does not alter those outputs or
    introduce a replacement segmentation algorithm.
    """
    edges = np.asarray(processed.edges, dtype=bool)
    if not np.any(edges):
        edges = np.asarray(processed.gradient_magnitude, dtype=np.float32) > 0.20
    if not np.any(edges):
        raise ValueError("The preprocessed image contains no usable boundary or gradient features.")

    evidence = edges.copy()
    ys, xs = np.where(evidence)
    y_min, y_max = int(ys.min()), int(ys.max())
    row_counts = np.count_nonzero(evidence, axis=1)
    span = max(y_max - y_min, 1)
    search_lo = max(y_min + 1, int(round(y_min + 0.38 * span)))
    search_hi = min(y_max - 1, int(round(y_min + 0.62 * span)))
    if search_hi < search_lo:
        search_lo, search_hi = y_min, y_max
    split = int(search_lo + np.argmin(row_counts[search_lo : search_hi + 1]))
    valley = row_counts[search_lo : search_hi + 1]
    threshold = max(1.0, float(np.percentile(valley, 25)))
    gap_lo = split
    gap_hi = split
    while gap_lo > search_lo and row_counts[gap_lo - 1] <= threshold:
        gap_lo -= 1
    while gap_hi < search_hi and row_counts[gap_hi + 1] <= threshold:
        gap_hi += 1
    observed_joint_gap_px = max(0, gap_hi - gap_lo + 1)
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
        "joint_split_row": split,
        "observed_joint_gap_px": observed_joint_gap_px,
        "bone_regions": {name: region[2] for name, region in regions.items()},
        "bone_evidence_counts": {name: int(np.count_nonzero(region[0])) for name, region in regions.items()},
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
        native_center_offset: np.ndarray | None = None,
    ) -> None:
        self.ssm = ssm
        self.height, self.width = image_shape
        if not np.isfinite(pixels_per_native_unit) or pixels_per_native_unit <= 0:
            raise ValueError("The shared projection scale must be finite and positive.")
        self.pixels_per_native_unit = float(pixels_per_native_unit)
        self.native_center_offset = np.asarray(
            ssm.mean_anatomical_centroid if native_center_offset is None else native_center_offset,
            dtype=np.float64,
        ).reshape(3)

    def _native_vertices(self, standardized_coefficients: np.ndarray) -> np.ndarray:
        stds = np.sqrt(np.maximum(self.ssm.eigenvalues[: len(standardized_coefficients)], 1e-12))
        return self.ssm.synthesize_vertices(standardized_coefficients * stds, clamp=True)

    def vertices(
        self, coefficients: np.ndarray, shared_pose: np.ndarray,
        relative_pose: np.ndarray | None = None,
    ) -> np.ndarray:
        mesh_vertices = self._native_vertices(coefficients)
        local = mesh_vertices - mesh_vertices.mean(axis=0)
        shared = np.asarray(shared_pose, dtype=np.float64)
        relative = np.zeros(3, dtype=np.float64) if relative_pose is None else np.asarray(relative_pose, dtype=np.float64)
        if len(shared) != 5 or len(relative) != 3:
            raise ValueError("Expected a 5-parameter shared pose and 3-parameter relative pose.")
        global_rotation = Rotation.from_euler("xyz", shared[2:5], degrees=False)
        relative_rotation = Rotation.from_euler("y", relative[2], degrees=False)
        rotated = global_rotation.apply(self.native_center_offset) + global_rotation.apply(relative_rotation.apply(local))
        u = self.width * (0.5 + shared[0] + relative[0]) + rotated[:, 0] * self.pixels_per_native_unit
        v = self.height * (0.5 + shared[1] + relative[1]) - rotated[:, 2] * self.pixels_per_native_unit
        return np.column_stack([u, v])

    def mesh(
        self, coefficients: np.ndarray, shared_pose: np.ndarray,
        relative_pose: np.ndarray | None = None,
    ) -> Any:
        """Synthesize in one shared scene frame plus an estimated tibial pose."""
        import trimesh

        vertices = self._native_vertices(coefficients)
        local = vertices - vertices.mean(axis=0)
        shared = np.asarray(shared_pose, dtype=np.float64)
        relative = np.zeros(3, dtype=np.float64) if relative_pose is None else np.asarray(relative_pose, dtype=np.float64)
        global_rotation = Rotation.from_euler("xyz", shared[2:5], degrees=False)
        relative_rotation = Rotation.from_euler("y", relative[2], degrees=False)
        rotated = global_rotation.apply(self.native_center_offset) + global_rotation.apply(relative_rotation.apply(local))
        rotated += np.array([
            (shared[0] + relative[0]) * self.width / self.pixels_per_native_unit,
            0.0,
            -(shared[1] + relative[1]) * self.height / self.pixels_per_native_unit,
        ])
        return trimesh.Trimesh(vertices=rotated, faces=self.ssm.reference_faces.copy(), process=False)

    def mask(
        self, coefficients: np.ndarray, shared_pose: np.ndarray,
        relative_pose: np.ndarray | None = None,
    ) -> np.ndarray:
        projected = np.rint(self.vertices(coefficients, shared_pose, relative_pose)).astype(np.int32)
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
    observed_joint_gap_px: float = 0.0,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    shared_pose = np.asarray(theta[:5], dtype=np.float64)
    idx = 5
    relative_pose = np.zeros(3, dtype=np.float64)
    has_pair = "femur" in names and "tibia" in names
    if has_pair:
        relative_pose[1] = float(theta[idx])
        relative_pose[2] = float(theta[idx + 1])
        idx += 2
    bone_losses: Dict[str, float] = {}
    projected_rows: Dict[str, Tuple[int, int]] = {}
    for name in names:
        projector = projectors[name]
        k = modes[name]
        coeffs = theta[idx : idx + k]
        idx += k
        target_edges, target_distance, _ = regions[name]
        bone_relative = relative_pose if name == "tibia" else None
        silhouette = projector.mask(coeffs, shared_pose, bone_relative)
        model_edges = _boundary(silhouette)
        rows = np.where(silhouette)[0]
        if len(rows):
            projected_rows[name] = (int(rows.min()), int(rows.max()))
        prior = 0.01 * float(np.mean(coeffs * coeffs))
        if not np.any(model_edges):
            bone_losses[name] = 10.0 + prior
            continue
        model_distance = cv2.distanceTransform((~model_edges).astype(np.uint8), cv2.DIST_L2, 3)
        diag = max(np.hypot(*target_edges.shape), 1.0)
        forward = float(np.mean(target_distance[model_edges])) / diag
        backward = float(np.mean(model_distance[target_edges])) / diag
        bone_losses[name] = 0.5 * forward + 0.5 * backward + prior
    joint_details: Dict[str, float] = {}
    joint_loss = 0.0
    if has_pair and all(name in projected_rows for name in ("femur", "tibia")):
        h, w = next(iter(projectors.values())).height, next(iter(projectors.values())).width
        predicted_gap = max(0, projected_rows["tibia"][0] - projected_rows["femur"][1] - 1)
        diagonal = max(float(np.hypot(h, w)), 1.0)
        joint_loss = abs(predicted_gap - observed_joint_gap_px) / diagonal
        joint_details = {
            "observed_joint_gap_px": float(observed_joint_gap_px),
            "projected_joint_gap_px": float(predicted_gap),
            "joint_gap_loss": float(joint_loss),
        }
    total = float(np.mean(list(bone_losses.values())) + 0.35 * joint_loss)
    return total, bone_losses, joint_details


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
    max_iter: int = 12,
    resolve_intersections: bool = False,
) -> ExperimentalFitResult:
    """Fit bone shapes under a shared knee pose and image-estimated joint relation.

    The shared projection pose keeps both bones in one scene frame. The tibia
    receives an image-estimated vertical adjustment for the visible joint gap
    and an in-plane rotation supported by the bone contours; lateral placement
    remains shared. The out-of-plane relation is unobservable in one AP view.
    Saved Denver pre-GPA centroid offsets provide weakly trusted native-frame
    placement, but physical axes and units are unverified and AP data cannot
    identify depth.
    """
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
        name: ArbitraryUnitProjector(
            ssms[name], processed.preprocessed.shape, pixels_per_native_unit,
            native_center_offset=ssms[name].mean_anatomical_centroid,
        )
        for name in names
    }
    mode_limits = {"femur": 6, "tibia": 8}
    modes = {name: min(mode_limits.get(name, 6), ssms[name].num_modes) for name in names}
    target_translations: Dict[str, np.ndarray] = {}
    for name in names:
        region_bbox = features["regions"][name][2]
        target_x = 0.5 * (region_bbox[0] + region_bbox[2])
        target_y = 0.5 * (region_bbox[1] + region_bbox[3])
        native_center = projectors[name].native_center_offset
        target_translations[name] = np.array([
            (target_x - 0.5 * w - native_center[0] * pixels_per_native_unit) / w,
            (0.5 * h - target_y - native_center[2] * pixels_per_native_unit) / h,
        ])
    shared_initial = np.mean(list(target_translations.values()), axis=0)
    x0: list[float] = [float(shared_initial[0]), float(shared_initial[1]), 0.0, 0.0, 0.0]
    bounds: list[Tuple[float, float]] = [(-0.45, 0.45), (-0.45, 0.45), (-0.55, 0.55), (-0.45, 0.45), (-0.45, 0.45)]
    has_pair = "femur" in names and "tibia" in names
    relative_initial = np.zeros(3, dtype=np.float64)
    if has_pair:
        relative_initial[1] = target_translations["tibia"][1] - shared_initial[1]
        x0.extend([float(relative_initial[1]), 0.0])
        bounds.extend([(-0.28, 0.28), (-0.40, 0.40)])
    for name in names:
        x0.extend([0.0] * modes[name])
        bounds.extend([(-3.0, 3.0)] * modes[name])
    regions = features["regions"]
    optimization_history: list[Dict[str, Any]] = []

    def objective(theta: np.ndarray) -> float:
        total, by_bone, joint = _objective(
            theta, projectors, names, regions, modes, features["observed_joint_gap_px"]
        )
        optimization_history.append(
            {
                "eval": len(optimization_history) + 1,
                "total_loss": total,
                **{f"{name}_loss": loss for name, loss in by_bone.items()},
                **joint,
            }
        )
        return total

    initial_theta = np.asarray(x0, dtype=np.float64)
    initial, initial_bone_losses, _ = _objective(
        initial_theta, projectors, names, regions, modes, features["observed_joint_gap_px"]
    )
    result = minimize(
        objective,
        initial_theta,
        method="Powell",
        bounds=bounds,
        options={"maxiter": int(max_iter), "xtol": 0.005, "ftol": 1e-6, "disp": False},
    )
    if not np.isfinite(result.fun):
        raise RuntimeError("Experimental image-space fitting produced a non-finite objective.")
    if float(result.fun) >= initial - 1e-7:
        raise ValueError("Image-conditioned fitting did not improve agreement with the image evidence.")
    theta = np.asarray(result.x, dtype=np.float64)
    shared_pose = theta[:5]
    idx = 5
    relative_pose = np.zeros(3, dtype=np.float64)
    if has_pair:
        relative_pose[1] = theta[idx]
        relative_pose[2] = theta[idx + 1]
        idx += 2
    meshes: Dict[str, Any] = {}
    parameters: Dict[str, Dict[str, Any]] = {}
    initial_parameters: Dict[str, Dict[str, Any]] = {}
    projected_boundaries: Dict[str, np.ndarray] = {}
    evidence_masks: Dict[str, np.ndarray] = {}
    _, final_bone_losses, joint_details = _objective(
        theta, projectors, names, regions, modes, features["observed_joint_gap_px"]
    )
    for name in names:
        k = modes[name]
        initial_coeffs = np.asarray(initial_theta[idx : idx + k], dtype=np.float64)
        coeffs = theta[idx : idx + k]
        idx += k
        bone_relative = relative_pose if name == "tibia" else None
        meshes[name] = projectors[name].mesh(coeffs, shared_pose, bone_relative)
        projected_boundaries[name] = _boundary(projectors[name].mask(coeffs, shared_pose, bone_relative))
        evidence_masks[name] = regions[name][0]
        stds = np.sqrt(np.maximum(ssms[name].eigenvalues[:k], 1e-12))
        effective_translation = shared_pose[:2] + (relative_pose[:2] if name == "tibia" else 0.0)
        effective_rotation = shared_pose[2:].copy()
        parameters[name] = {
            "image_translation_fraction": np.asarray(effective_translation).tolist(),
            "rotation_radians": effective_rotation.tolist(),
            "relative_in_plane_rotation_radians": float(relative_pose[2]) if name == "tibia" else 0.0,
            "shared_knee_pose": shared_pose.tolist(),
            "relative_tibia_pose": relative_pose.tolist() if name == "tibia" else [0.0, 0.0, 0.0],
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
            "image_translation_fraction": np.asarray(
                shared_initial + (relative_initial[:2] if name == "tibia" else 0.0)
            ).tolist(),
            "rotation_radians": [0.0, 0.0, 0.0],
            "relative_in_plane_rotation_radians": 0.0,
            "shared_knee_pose": [*shared_initial.tolist(), 0.0, 0.0, 0.0],
            "relative_tibia_pose": relative_initial.tolist() if name == "tibia" else [0.0, 0.0, 0.0],
            "pca_coefficients_standardized": initial_coeffs.tolist(),
            "pca_coefficients_native": (initial_coeffs * stds).tolist(),
            "num_modes_optimized": k,
        }
    # A single AP view cannot identify depth. Keep the paired centroid-derived
    # estimate intact and report that uncertainty instead of shifting tibia
    # depth solely to clear an intersection.
    centroid_delta = None
    if has_pair:
        centroid_delta = (
            np.asarray(ssms["femur"].mean_anatomical_centroid, dtype=np.float64)
            - np.asarray(ssms["tibia"].mean_anatomical_centroid, dtype=np.float64)
        ).tolist()
    positioning = {
        "status": "estimated_shared_knee_frame",
        "method": "shared global pose plus image-fitted tibial vertical joint-gap shift and in-plane rotation around paired SSM centroids; lateral translation is shared",
        "verified": False,
        "source_coordinate_units": "unknown model-native units",
        "source_axes_verified": False,
        "paired_centroid_delta_femur_minus_tibia_native_units": centroid_delta,
        "shared_knee_pose": shared_pose.tolist(),
        "tibia_relative_pose": relative_pose.tolist(),
        "depth": "unobservable from a single AP image; estimated from saved paired centroids",
        **joint_details,
    }
    if resolve_intersections:
        positioning["collision_check"] = "not applied; preserves estimated paired depth placement"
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
            "joint_split_row": features["joint_split_row"],
            "observed_joint_gap_px": features["observed_joint_gap_px"],
            "bbox": features["bbox"],
            "bone_regions": features["bone_regions"],
            "bone_evidence_counts": features["bone_evidence_counts"],
            "pixels_per_native_unit": pixels_per_native_unit,
            "feature_method": "existing preprocessed edge map split at its lowest central row-density valley; not a new segmentation",
            "shared_pose_parameters": ["tx_fraction", "ty_fraction", "rx_rad", "ry_rad", "rz_rad"],
            "relative_tibia_parameters": ["dx_fraction", "dy_fraction", "rotation_y_rad"],
            "optimized_modes_by_bone": modes,
        },
        evidence_masks=evidence_masks,
        optimization_history=optimization_history,
        positioning=positioning,
        overlay=overlay,
        warnings=[
            "Single-view uncalibrated arbitrary-unit fit; depth and out-of-plane anatomy are ambiguous.",
            "SSM coefficients are image-conditioned candidates, not patient-specific validated anatomy.",
            "Bone-specific evidence uses existing edges divided at a central row-density valley; semantic segmentation is not available in ProcessedXRay.",
            "Relative femur/tibia placement uses saved mean centroids whose shared axes remain unverified; tibial vertical shift and in-plane rotation are image-estimated from the edge evidence.",
        ],
    )
