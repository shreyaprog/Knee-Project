"""Quantitative 3D surface evaluation, geometric morphometrics, and 2D projection metrics.

Important Workflow Separation:
    - Workflow A (Synthetic / Reference 3D Validation): Evaluates both 3D surface
      errors against known ground-truth meshes AND 2D projection alignment.
    - Workflow B (Real Kaggle X-Ray Reconstruction): Evaluates ONLY 2D image-space
      alignment, optimization convergence, and morphometric plausibility.
      NEVER reports 3D RMSE, Hausdorff distance, or clinical accuracy when paired
      3D ground truth is unavailable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from src.image_processing import (
    ProcessedXRay,
    chamfer_distance_loss,
    contour_to_contour_loss,
    extract_drr_features,
    gradient_correlation_loss,
    normalized_cross_correlation_loss,
    weighted_edge_matching_loss,
)

logger = logging.getLogger(__name__)


@dataclass
class SurfaceErrorMetrics:
    """3D point-to-triangle surface error metrics between predicted and ground-truth meshes."""

    bone_name: str
    units: str
    num_sampled_points: int
    rmse: float
    mean_distance: float
    median_distance: float
    max_distance: float
    hausdorff_distance: float
    symmetric_chamfer_distance: float
    pred_to_gt_mean: float
    gt_to_pred_mean: float


@dataclass
class BoneGeometricMetrics:
    """3D morphometric summary of a reconstructed or ground-truth bone mesh."""

    bone_name: str
    units: str
    bbox_dimensions: Tuple[float, float, float]
    bone_length: float
    width_to_length_ratio: float
    depth_to_length_ratio: float
    principal_axes: List[List[float]]  # 3x3 eigenvectors ordered major -> minor
    principal_extents: Tuple[float, float, float]
    surface_area: float
    volume: Optional[float]
    is_watertight: bool


@dataclass
class Projection2DMetrics:
    """2D image-space alignment metrics between a target radiograph and a rendered DRR."""

    view_name: str
    contour_chamfer_loss: float
    contour_to_contour_dist: float
    edge_overlap_f1_within_2px: float
    weighted_edge_matching_score: float
    gradient_correlation: float
    normalized_cross_correlation: float


def _point_to_triangles_distance(
    points: np.ndarray,
    tri_vertices: np.ndarray,
) -> np.ndarray:
    """Compute exact Euclidean distance from each point (M, 3) to candidate triangles (M, K, 3, 3) or (M, 3, 3).

    Vectorized Ericson (Real-Time Collision Detection) closest-point-on-triangle algorithm.
    Input ``points`` has shape ``(N, 3)`` and ``tri_vertices`` has shape ``(N, 3, 3)``.
    """
    a = tri_vertices[:, 0, :]
    b = tri_vertices[:, 1, :]
    c = tri_vertices[:, 2, :]

    ab = b - a
    ac = c - a
    ap = points - a

    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)
    d3 = np.sum(ab * (points - b), axis=1)
    d4 = np.sum(ac * (points - b), axis=1)
    d5 = np.sum(ab * (points - c), axis=1)
    d6 = np.sum(ac * (points - c), axis=1)

    # Start with vertex checks, then edges, then face interior
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default to barycentric projection inside triangle
    denom = np.where(np.abs(va + vb + vc) > 1e-12, va + vb + vc, 1e-12)
    v_bary = vb / denom
    w_bary = vc / denom
    closest = a + ab * v_bary[:, None] + ac * w_bary[:, None]

    # Region A (vertex A)
    mask_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest[mask_a] = a[mask_a]

    # Region B (vertex B)
    mask_b = (d3 >= 0.0) & (d4 <= d3)
    closest[mask_b] = b[mask_b]

    # Region C (vertex C)
    mask_c = (d6 >= 0.0) & (d5 <= d6)
    closest[mask_c] = c[mask_c]

    # Edge AB
    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~mask_a) & (~mask_b)
    denom_ab = np.where(np.abs(d1 - d3) > 1e-12, d1 - d3, 1e-12)
    v_ab = (d1 / denom_ab)[:, None]
    closest[mask_ab] = a[mask_ab] + v_ab[mask_ab] * ab[mask_ab]

    # Edge AC
    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~mask_a) & (~mask_c)
    denom_ac = np.where(np.abs(d2 - d6) > 1e-12, d2 - d6, 1e-12)
    w_ac = (d2 / denom_ac)[:, None]
    closest[mask_ac] = a[mask_ac] + w_ac[mask_ac] * ac[mask_ac]

    # Edge BC
    mask_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & (~mask_b) & (~mask_c)
    num_bc = d4 - d3
    den_bc = (d4 - d3) + (d5 - d6)
    den_bc = np.where(np.abs(den_bc) > 1e-12, den_bc, 1e-12)
    w_bc = (num_bc / den_bc)[:, None]
    closest[mask_bc] = b[mask_bc] + w_bc[mask_bc] * (c[mask_bc] - b[mask_bc])

    return np.linalg.norm(points - closest, axis=1)


def compute_point_to_mesh_distances(
    query_points: np.ndarray,
    target_mesh: trimesh.Trimesh,
    candidate_k: int = 12,
) -> np.ndarray:
    """Compute point-to-triangle-surface distances from ``query_points`` to ``target_mesh``."""
    pts = np.asarray(query_points, dtype=np.float64)
    tris = target_mesh.vertices[target_mesh.faces]  # (F, 3, 3)
    if len(tris) == 0:
        raise ValueError("Target mesh has no faces.")

    centroids = tris.mean(axis=1)
    k = min(candidate_k, len(tris))
    tree = cKDTree(centroids)
    _, nn_idx = tree.query(pts, k=k)
    if k == 1:
        nn_idx = nn_idx[:, None]

    n_pts = len(pts)
    pts_rep = np.repeat(pts, k, axis=0)
    tris_cand = tris[nn_idx.ravel()]
    dists = _point_to_triangles_distance(pts_rep, tris_cand).reshape(n_pts, k)
    return np.min(dists, axis=1)


def _deterministic_surface_sample(
    mesh: trimesh.Trimesh,
    num_points: int = 2500,
    seed: int = 42,
) -> np.ndarray:
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        pts, _ = trimesh.sample.sample_surface(mesh, count=num_points)
    finally:
        np.random.set_state(rng_state)
    return np.asarray(pts, dtype=np.float64)


def compute_3d_surface_metrics(
    predicted_mesh: trimesh.Trimesh,
    ground_truth_mesh: trimesh.Trimesh,
    bone_name: str = "bone",
    num_samples: int = 2500,
    units: str = "native_units",
    seed: int = 42,
) -> SurfaceErrorMetrics:
    """Evaluate 3D point-to-surface errors between predicted and ground-truth meshes."""
    pts_pred = _deterministic_surface_sample(predicted_mesh, num_points=num_samples, seed=seed)
    pts_gt = _deterministic_surface_sample(ground_truth_mesh, num_points=num_samples, seed=seed + 1)

    d_pred_to_gt = compute_point_to_mesh_distances(pts_pred, ground_truth_mesh)
    d_gt_to_pred = compute_point_to_mesh_distances(pts_gt, predicted_mesh)
    all_dists = np.concatenate([d_pred_to_gt, d_gt_to_pred])

    rmse = float(np.sqrt(np.mean(all_dists ** 2)))
    mean_d = float(np.mean(all_dists))
    med_d = float(np.median(all_dists))
    max_d = float(np.max(all_dists))
    hausdorff = float(max(np.max(d_pred_to_gt), np.max(d_gt_to_pred)))
    sym_chamfer = float(0.5 * (np.mean(d_pred_to_gt) + np.mean(d_gt_to_pred)))

    return SurfaceErrorMetrics(
        bone_name=bone_name,
        units=units,
        num_sampled_points=int(num_samples),
        rmse=rmse,
        mean_distance=mean_d,
        median_distance=med_d,
        max_distance=max_d,
        hausdorff_distance=hausdorff,
        symmetric_chamfer_distance=sym_chamfer,
        pred_to_gt_mean=float(np.mean(d_pred_to_gt)),
        gt_to_pred_mean=float(np.mean(d_gt_to_pred)),
    )


def compute_geometric_measurements(
    mesh: trimesh.Trimesh,
    bone_name: str = "bone",
    units: str = "native_units",
) -> BoneGeometricMetrics:
    """Compute anatomical bounding-box, principal axes, ratios, area, and volume."""
    extents = np.asarray(mesh.extents, dtype=np.float64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    centered = verts - verts.mean(axis=0)

    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    axes = eigvecs[:, order].T  # rows = major -> minor principal axes

    proj = centered @ axes.T
    p_extents = proj.max(axis=0) - proj.min(axis=0)
    bone_length = float(p_extents[0])
    width = float(extents[0])
    depth = float(extents[1])

    is_wt = bool(mesh.is_watertight)
    vol = float(abs(mesh.volume)) if is_wt else None

    return BoneGeometricMetrics(
        bone_name=bone_name,
        units=units,
        bbox_dimensions=(float(extents[0]), float(extents[1]), float(extents[2])),
        bone_length=bone_length,
        width_to_length_ratio=float(width / max(bone_length, 1e-8)),
        depth_to_length_ratio=float(depth / max(bone_length, 1e-8)),
        principal_axes=axes.tolist(),
        principal_extents=(float(p_extents[0]), float(p_extents[1]), float(p_extents[2])),
        surface_area=float(mesh.area),
        volume=vol,
        is_watertight=is_wt,
    )


def compute_2d_projection_metrics(
    target_features: ProcessedXRay,
    drr_image: np.ndarray,
    view_name: str,
    edge_tolerance_px: float = 2.0,
) -> Projection2DMetrics:
    """Compute 2D projection alignment metrics between target X-ray and DRR."""
    drr_feat = extract_drr_features(drr_image)
    t_edges = target_features.edges.astype(bool)
    d_edges = drr_feat["edges"].astype(bool)

    chamfer_l = chamfer_distance_loss(
        t_edges, d_edges, target_features.distance_transform, drr_feat["distance_transform"]
    )
    c2c_dist = contour_to_contour_loss(
        target_features.contour_points, drr_feat["edge_points"], target_features.denoised.shape
    )

    # Edge overlap F1 within tolerance radius
    if np.any(t_edges) and np.any(d_edges):
        precision = float(np.mean(target_features.distance_transform[d_edges] <= edge_tolerance_px))
        recall = float(np.mean(drr_feat["distance_transform"][t_edges] <= edge_tolerance_px))
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-8 else 0.0
    else:
        f1 = 0.0

    wems_loss = weighted_edge_matching_loss(
        t_edges, target_features.edge_weights, drr_feat["distance_transform"]
    )
    grad_loss = gradient_correlation_loss(
        target_features.grad_x, target_features.grad_y, drr_feat["grad_x"], drr_feat["grad_y"]
    )
    ncc_loss = normalized_cross_correlation_loss(target_features.denoised, drr_feat["norm"])

    return Projection2DMetrics(
        view_name=view_name,
        contour_chamfer_loss=float(chamfer_l),
        contour_to_contour_dist=float(c2c_dist),
        edge_overlap_f1_within_2px=float(f1),
        weighted_edge_matching_score=float(1.0 - wems_loss),
        gradient_correlation=float(1.0 - 2.0 * grad_loss),
        normalized_cross_correlation=float(1.0 - 2.0 * ncc_loss),
    )


def save_evaluation_report(
    output_dir: Path | str,
    workflow_type: str,
    projection_metrics: List[Projection2DMetrics],
    geometric_metrics: List[BoneGeometricMetrics],
    surface_metrics: Optional[List[SurfaceErrorMetrics]] = None,
    extra_notes: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Save JSON and CSV evaluation reports cleanly distinguishing synthetic vs real workflows."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    has_gt = surface_metrics is not None and len(surface_metrics) > 0
    report: Dict[str, Any] = {
        "workflow_type": workflow_type,
        "has_3d_ground_truth": has_gt,
        "scientific_disclaimer": (
            "Synthetic/reference 3D evaluation against known ground-truth meshes."
            if has_gt
            else "Real radiograph evaluation WITHOUT 3D ground truth; 2D metrics measure "
            "image-space alignment only and do NOT represent 3D anatomical accuracy."
        ),
        "projection_2d_metrics": [asdict(m) for m in projection_metrics],
        "geometric_measurements": [asdict(g) for g in geometric_metrics],
        "surface_3d_errors": [asdict(s) for s in surface_metrics] if has_gt else None,
        "extra_notes": extra_notes or {},
    }

    json_path = out / "evaluation_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Flat CSV summary
    rows: List[Dict[str, Any]] = []
    for pm in projection_metrics:
        rows.append({"category": "2d_projection", "name": pm.view_name, **asdict(pm)})
    for gm in geometric_metrics:
        d = asdict(gm)
        d.pop("principal_axes", None)
        rows.append({"category": "3d_geometry", "name": gm.bone_name, **d})
    if surface_metrics:
        for sm in surface_metrics:
            rows.append({"category": "3d_surface_error", "name": sm.bone_name, **asdict(sm)})

    csv_path = out / "evaluation_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logger.info("Saved evaluation report to %s and %s", json_path, csv_path)
    return json_path, csv_path
