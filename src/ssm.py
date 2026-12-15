"""Statistical Shape Modeling (SSM) with Correspondence, GPA, and PCA.

Methodology:
    1. Reference mesh selection & preprocessing.
    2. Non-rigid surface correspondence (rigid ICP initialization + smooth
       Thin-Plate-Spline / RBF deformation, or optional CPD via ``pycpd``).
    3. Generalized Procrustes Analysis (GPA) with configurable scale handling.
    4. Numerically efficient SVD-based PCA on flattened 3D shape vectors:
           m(b) = m_bar + Phi @ b
       with statistically motivated coefficient bounds:
           -k * sqrt(lambda_i) <= b_i <= +k * sqrt(lambda_i).
    5. Safe NPZ serialization (``allow_pickle=False``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from src.mesh_utils import (
    clean_mesh,
    compute_rigid_alignment_kabsch,
    icp_align,
    validate_mesh,
)

logger = logging.getLogger(__name__)

SSM_FORMAT_VERSION = "1.0.0"


def _try_import_pycpd() -> Any:
    try:
        from pycpd import DeformableRegistration  # type: ignore

        return DeformableRegistration
    except ImportError:
        return None


@dataclass
class CorrespondenceResult:
    """Diagnostics and registered vertices for a single mesh correspondence."""

    mesh_name: str
    registered_vertices: np.ndarray  # (N_ref, 3)
    mean_surface_error_mm: float
    max_surface_error_mm: float
    rmse_mm: float
    is_acceptable: bool
    method: str
    warning: Optional[str] = None


@dataclass
class GPAResult:
    """Output of Generalized Procrustes Analysis."""

    aligned_shapes: np.ndarray  # (M, N, 3)
    mean_shape: np.ndarray  # (N, 3)
    transforms: List[np.ndarray]  # List of M 4x4 alignment matrices
    scales: List[float]
    iterations: int
    converged: bool
    rms_change_history: List[float]


def select_reference_mesh(
    meshes: Sequence[trimesh.Trimesh],
    names: Optional[Sequence[str]] = None,
) -> Tuple[int, trimesh.Trimesh]:
    """Select the medoid mesh (closest to median bounding-box extents) as reference."""
    if not meshes:
        raise ValueError("Cannot select reference mesh from an empty sequence.")
    if len(meshes) == 1:
        return 0, meshes[0].copy()

    extents = np.vstack([m.extents for m in meshes])
    median_ext = np.median(extents, axis=0)
    dists = np.linalg.norm((extents - median_ext) / np.maximum(median_ext, 1e-6), axis=1)
    idx = int(np.argmin(dists))
    name = names[idx] if names else f"mesh_{idx}"
    logger.info("Selected reference mesh index %d ('%s') with extents %s.", idx, name, extents[idx].round(2))
    return idx, meshes[idx].copy()


def _sample_target_surface(mesh: trimesh.Trimesh, num_points: int = 8000, seed: int = 42) -> np.ndarray:
    """Deterministically sample points across a target mesh surface."""
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        pts, _ = trimesh.sample.sample_surface(mesh, count=max(num_points, len(mesh.vertices)))
    finally:
        np.random.set_state(rng_state)
    return np.vstack([mesh.vertices, pts]).astype(np.float64)


def compute_nonrigid_correspondence_icp_rbf(
    reference_mesh: trimesh.Trimesh,
    target_mesh: trimesh.Trimesh,
    max_icp_iter: int = 35,
    smoothing_schedule: Sequence[float] = (40.0, 12.0, 3.0, 0.6),
    n_control_points: int = 180,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Establish vertex-to-surface correspondence from reference topology onto target mesh.

    Pipeline:
        1. Rigid ICP alignment of ``reference_mesh.vertices`` onto ``target_mesh`` surface.
        2. Multi-scale Thin-Plate-Spline (RBF) displacement field fitting with
           decreasing smoothing regularization to smoothly deform reference vertices
           onto the target geometry while preserving reference triangle connectivity.
        3. Final closest-point surface projection with small-step damping.
    """
    ref_verts = np.asarray(reference_mesh.vertices, dtype=np.float64)
    tgt_surface_pts = _sample_target_surface(target_mesh, num_points=6000, seed=seed)
    tgt_tree = cKDTree(tgt_surface_pts)

    # Step 1: Rigid ICP initialization
    deformed, _, _ = icp_align(
        ref_verts,
        tgt_surface_pts,
        max_iterations=max_icp_iter,
        tolerance=1e-4,
        allow_scaling=True,
        init_centroid_align=True,
    )

    # Choose deterministic subset of control vertices for RBF efficiency
    n_verts = len(deformed)
    step = max(1, n_verts // max(1, n_control_points))
    ctrl_indices = np.arange(0, n_verts, step, dtype=np.int64)

    # Step 2: Coarse-to-fine RBF/TPS deformation
    for smoothing in smoothing_schedule:
        ctrl_pts = deformed[ctrl_indices]
        dists, nn_idx = tgt_tree.query(ctrl_pts, k=1)
        tgt_matches = tgt_surface_pts[nn_idx]
        displacements = tgt_matches - ctrl_pts

        # Reject extreme outlier correspondences (> 3x median distance)
        med = max(float(np.median(dists)), 1e-3)
        inlier_mask = dists <= max(3.5 * med, 5.0)
        if np.sum(inlier_mask) >= 12:
            ctrl_fit = ctrl_pts[inlier_mask]
            disp_fit = displacements[inlier_mask]
        else:
            ctrl_fit = ctrl_pts
            disp_fit = displacements

        rbf = RBFInterpolator(
            ctrl_fit,
            disp_fit,
            kernel="thin_plate_spline",
            smoothing=float(smoothing),
        )
        deformed = deformed + rbf(deformed)

    # Step 3: Gentle final surface projection
    _, nn_final = tgt_tree.query(deformed, k=1)
    deformed = 0.75 * tgt_surface_pts[nn_final] + 0.25 * deformed

    # Evaluate bidirectional surface alignment quality
    fwd_dists, _ = tgt_tree.query(deformed, k=1)
    def_tree = cKDTree(deformed)
    bwd_dists, _ = def_tree.query(target_mesh.vertices, k=1)
    all_dists = np.concatenate([fwd_dists, bwd_dists])

    metrics = {
        "mean_error_mm": float(np.mean(all_dists)),
        "max_error_mm": float(np.max(all_dists)),
        "rmse_mm": float(np.sqrt(np.mean(all_dists ** 2))),
        "forward_mean_mm": float(np.mean(fwd_dists)),
        "backward_mean_mm": float(np.mean(bwd_dists)),
    }
    return deformed, metrics


def compute_nonrigid_correspondence_cpd(
    reference_mesh: trimesh.Trimesh,
    target_mesh: trimesh.Trimesh,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Establish correspondence using Coherent Point Drift (optional ``pycpd``)."""
    DeformableRegistration = _try_import_pycpd()
    if DeformableRegistration is None:
        raise ImportError("pycpd is not installed. Use correspondence_method='icp_rbf'.")

    ref_verts = np.asarray(reference_mesh.vertices, dtype=np.float64)
    tgt_pts = _sample_target_surface(target_mesh, num_points=min(len(ref_verts), 1500), seed=seed)

    # Rigid ICP pre-alignment helps CPD converge reliably
    aligned_ref, _, _ = icp_align(ref_verts, tgt_pts, max_iterations=25, allow_scaling=True)
    reg = DeformableRegistration(X=tgt_pts, Y=aligned_ref, alpha=2.0, beta=2.0, max_iterations=60)
    deformed, _ = reg.register()

    tgt_tree = cKDTree(tgt_pts)
    fwd_dists, _ = tgt_tree.query(deformed, k=1)
    def_tree = cKDTree(deformed)
    bwd_dists, _ = def_tree.query(target_mesh.vertices, k=1)
    all_dists = np.concatenate([fwd_dists, bwd_dists])

    metrics = {
        "mean_error_mm": float(np.mean(all_dists)),
        "max_error_mm": float(np.max(all_dists)),
        "rmse_mm": float(np.sqrt(np.mean(all_dists ** 2))),
        "forward_mean_mm": float(np.mean(fwd_dists)),
        "backward_mean_mm": float(np.mean(bwd_dists)),
    }
    return deformed, metrics


def establish_correspondence(
    meshes: Sequence[trimesh.Trimesh],
    mesh_names: Optional[Sequence[str]] = None,
    reference_index: Optional[int] = None,
    method: str = "icp_rbf",
    max_acceptable_mean_error_mm: float = 4.0,
    seed: int = 42,
) -> Tuple[trimesh.Trimesh, List[CorrespondenceResult]]:
    """Establish consistent topology and vertex correspondence across a training set."""
    if len(meshes) < 2:
        raise ValueError("At least 2 meshes are required to establish shape correspondence.")

    cleaned = [clean_mesh(m) for m in meshes]
    names = list(mesh_names) if mesh_names is not None else [f"sample_{i:03d}" for i in range(len(cleaned))]

    for i, m in enumerate(cleaned):
        rep = validate_mesh(m)
        if not rep.is_valid:
            raise ValueError(f"Training mesh '{names[i]}' failed validation: {rep.warnings}")

    if reference_index is None:
        ref_idx, ref_mesh = select_reference_mesh(cleaned, names)
    else:
        ref_idx = int(reference_index)
        ref_mesh = cleaned[ref_idx].copy()

    results: List[CorrespondenceResult] = []
    for i, (m, name) in enumerate(zip(cleaned, names)):
        if i == ref_idx:
            results.append(
                CorrespondenceResult(
                    mesh_name=name,
                    registered_vertices=np.asarray(ref_mesh.vertices, dtype=np.float64).copy(),
                    mean_surface_error_mm=0.0,
                    max_surface_error_mm=0.0,
                    rmse_mm=0.0,
                    is_acceptable=True,
                    method="reference",
                )
            )
            continue

        if method == "cpd":
            try:
                verts, metrics = compute_nonrigid_correspondence_cpd(ref_mesh, m, seed=seed + i)
                used_method = "cpd"
            except ImportError as exc:
                logger.warning("%s Falling back to 'icp_rbf'.", exc)
                verts, metrics = compute_nonrigid_correspondence_icp_rbf(ref_mesh, m, seed=seed + i)
                used_method = "icp_rbf"
        elif method == "icp_rbf":
            verts, metrics = compute_nonrigid_correspondence_icp_rbf(ref_mesh, m, seed=seed + i)
            used_method = "icp_rbf"
        else:
            raise ValueError(f"Unknown correspondence method '{method}'. Use 'icp_rbf' or 'cpd'.")

        acceptable = metrics["mean_error_mm"] <= max_acceptable_mean_error_mm
        warning = None
        if not acceptable:
            warning = (
                f"Correspondence mean error ({metrics['mean_error_mm']:.2f} mm) exceeds "
                f"threshold ({max_acceptable_mean_error_mm:.2f} mm) for '{name}'."
            )
            logger.warning(warning)

        results.append(
            CorrespondenceResult(
                mesh_name=name,
                registered_vertices=verts,
                mean_surface_error_mm=metrics["mean_error_mm"],
                max_surface_error_mm=metrics["max_error_mm"],
                rmse_mm=metrics["rmse_mm"],
                is_acceptable=acceptable,
                method=used_method,
                warning=warning,
            )
        )

    return ref_mesh, results


def generalized_procrustes_analysis(
    shapes: np.ndarray,
    normalize_scale: bool = False,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> GPAResult:
    """Perform Generalized Procrustes Analysis (GPA) on corresponded shapes.

    Args:
        shapes: Array of shape ``(M, N, 3)`` with M corresponded 3D shapes.
        normalize_scale: If True, removes isotropic scale (similarity alignment).
            Keep False when anatomical size variation should be retained in the SSM.
        max_iter: Maximum Procrustes iterations.
        tol: Convergence threshold on RMS change of the mean shape.
    """
    arr = np.asarray(shapes, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected shapes array of shape (M, N, 3), got {arr.shape}.")
    m_shapes, _, _ = arr.shape
    if m_shapes < 2:
        raise ValueError("GPA requires at least 2 shapes.")

    # Center all shapes at origin
    aligned = arr - arr.mean(axis=1, keepdims=True)
    if normalize_scale:
        norms = np.sqrt(np.sum(aligned ** 2, axis=(1, 2), keepdims=True))
        aligned = aligned / np.maximum(norms, 1e-12)

    # Anchor orientation to the first shape
    reference = aligned[0].copy()
    mean_shape = reference.copy()

    transforms = [np.eye(4, dtype=np.float64) for _ in range(m_shapes)]
    scales = [1.0] * m_shapes
    rms_history: List[float] = []
    converged = False

    for it in range(max_iter):
        new_aligned = np.empty_like(aligned)
        for i in range(m_shapes):
            mat, sc = compute_rigid_alignment_kabsch(
                aligned[i], mean_shape, allow_scaling=normalize_scale
            )
            new_aligned[i] = (aligned[i] @ mat[:3, :3].T) + mat[:3, 3]
            transforms[i] = mat @ transforms[i]
            scales[i] *= sc

        new_mean = new_aligned.mean(axis=0)
        # Re-center and align mean to anchor reference to prevent drift
        new_mean = new_mean - new_mean.mean(axis=0)
        if normalize_scale:
            mean_norm = float(np.sqrt(np.sum(new_mean ** 2)))
            new_mean = new_mean / max(mean_norm, 1e-12)
        anchor_mat, _ = compute_rigid_alignment_kabsch(new_mean, reference, allow_scaling=False)
        new_mean = (new_mean @ anchor_mat[:3, :3].T) + anchor_mat[:3, 3]
        new_aligned = (new_aligned @ anchor_mat[:3, :3].T) + anchor_mat[:3, 3]
        for i in range(m_shapes):
            transforms[i] = anchor_mat @ transforms[i]

        rms_change = float(np.sqrt(np.mean(np.sum((new_mean - mean_shape) ** 2, axis=1))))
        rms_history.append(rms_change)
        aligned = new_aligned
        mean_shape = new_mean

        if rms_change < tol:
            converged = True
            logger.debug("GPA converged in %d iterations (rms_change=%.2e).", it + 1, rms_change)
            break

    return GPAResult(
        aligned_shapes=aligned,
        mean_shape=mean_shape,
        transforms=transforms,
        scales=scales,
        iterations=len(rms_history),
        converged=converged,
        rms_change_history=rms_history,
    )


class StatisticalShapeModel:
    """PCA-based 3D Statistical Shape Model for a single anatomical bone (femur or tibia)."""

    def __init__(
        self,
        bone_name: str,
        mean_shape: np.ndarray,
        components: np.ndarray,
        eigenvalues: np.ndarray,
        explained_variance_ratio: np.ndarray,
        reference_vertices: np.ndarray,
        reference_faces: np.ndarray,
        gpa_normalize_scale: bool = False,
        coeff_sigma_bound: float = 3.0,
        mean_anatomical_centroid: Optional[np.ndarray] = None,
        training_metadata: Optional[Dict[str, Any]] = None,
        coordinate_system: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.bone_name = str(bone_name).lower()
        self.mean_shape = np.asarray(mean_shape, dtype=np.float64).reshape(-1)
        self.components = np.asarray(components, dtype=np.float64)
        self.eigenvalues = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
        self.explained_variance_ratio = np.asarray(explained_variance_ratio, dtype=np.float64).reshape(-1)
        self.reference_vertices = np.asarray(reference_vertices, dtype=np.float64)
        self.reference_faces = np.asarray(reference_faces, dtype=np.int64)
        self.gpa_normalize_scale = bool(gpa_normalize_scale)
        self.coeff_sigma_bound = float(coeff_sigma_bound)
        if mean_anatomical_centroid is not None:
            self.mean_anatomical_centroid = np.asarray(mean_anatomical_centroid, dtype=np.float64).reshape(3)
        else:
            self.mean_anatomical_centroid = np.zeros(3, dtype=np.float64)
        self.training_metadata = training_metadata or {}
        self.coordinate_system = coordinate_system or {
            "name": "Anatomical_XYZ_RightHanded",
            "units": "mm",
        }

        self._validate_internal()

    def _validate_internal(self) -> None:
        if self.mean_shape.ndim != 1 or self.mean_shape.size % 3 != 0:
            raise ValueError("mean_shape must be flattened (3*N,).")
        n_dof = self.mean_shape.size
        if self.components.ndim != 2 or self.components.shape[0] != n_dof:
            raise ValueError(
                f"components shape {self.components.shape} incompatible with mean_shape size {n_dof}."
            )
        k = self.components.shape[1]
        if self.eigenvalues.shape != (k,) or self.explained_variance_ratio.shape != (k,):
            raise ValueError("eigenvalues and explained_variance_ratio must match number of modes.")
        if not np.all(np.isfinite(self.mean_shape)) or not np.all(np.isfinite(self.components)):
            raise ValueError("SSM contains non-finite values.")

    @property
    def num_vertices(self) -> int:
        return int(self.mean_shape.size // 3)

    @property
    def num_modes(self) -> int:
        return int(self.components.shape[1])

    @property
    def has_verified_physical_frame(self) -> bool:
        """Whether this model declares the mm/world frame required by DRR projection."""
        units_verified = self.coordinate_system.get("units") == "mm" and (
            self.coordinate_system.get("units_verified") is True
            or self.coordinate_system.get("name") == "Anatomical_XYZ_RightHanded"
        )
        axes_verified = self.coordinate_system.get("axes_verified") is True or (
            self.coordinate_system.get("name") == "Anatomical_XYZ_RightHanded"
        )
        return bool(units_verified and axes_verified)

    @property
    def cumulative_variance_ratio(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio)

    def get_mean_vertices(self) -> np.ndarray:
        return self.mean_shape.reshape(self.num_vertices, 3).copy()

    def get_mean_mesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(
            vertices=self.get_mean_vertices(),
            faces=self.reference_faces.copy(),
            process=False,
        )

    def select_num_modes(
        self,
        variance_threshold: float = 0.95,
        max_modes: Optional[int] = None,
    ) -> int:
        """Select number of modes reaching ``variance_threshold`` (capped by ``max_modes``)."""
        if self.num_modes == 0:
            return 0
        cum = self.cumulative_variance_ratio
        idx = int(np.searchsorted(cum, variance_threshold, side="left")) + 1
        k = min(idx, self.num_modes)
        if max_modes is not None:
            k = min(k, int(max_modes))
        return max(1, k)

    def get_coefficient_bounds(
        self,
        n_modes: Optional[int] = None,
        sigma_bound: Optional[float] = None,
    ) -> List[Tuple[float, float]]:
        """Return statistically motivated bounds [-k*sqrt(lambda_i), +k*sqrt(lambda_i)]."""
        k_sigma = self.coeff_sigma_bound if sigma_bound is None else float(sigma_bound)
        m = self.num_modes if n_modes is None else min(int(n_modes), self.num_modes)
        stds = np.sqrt(np.maximum(self.eigenvalues[:m], 1e-12))
        return [(-k_sigma * float(s), k_sigma * float(s)) for s in stds]

    def clamp_coefficients(
        self,
        b: Sequence[float] | np.ndarray,
        sigma_bound: Optional[float] = None,
    ) -> np.ndarray:
        """Clamp PCA coefficients within +/- k*sqrt(lambda_i)."""
        b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
        m = min(len(b_arr), self.num_modes)
        k_sigma = self.coeff_sigma_bound if sigma_bound is None else float(sigma_bound)
        limits = k_sigma * np.sqrt(np.maximum(self.eigenvalues[:m], 1e-12))
        return np.clip(b_arr[:m], -limits, limits)

    def synthesize_vertices(
        self,
        coefficients: Optional[Sequence[float] | np.ndarray] = None,
        clamp: bool = True,
        sigma_bound: Optional[float] = None,
    ) -> np.ndarray:
        """Synthesize 3D vertices m(b) = m_bar + Phi @ b."""
        if coefficients is None or len(coefficients) == 0:
            return self.get_mean_vertices()
        b = np.asarray(coefficients, dtype=np.float64).reshape(-1)
        m = min(len(b), self.num_modes)
        b_use = self.clamp_coefficients(b[:m], sigma_bound=sigma_bound) if clamp else b[:m]
        flat = self.mean_shape + self.components[:, :m] @ b_use
        return flat.reshape(self.num_vertices, 3)

    def synthesize_mesh(
        self,
        coefficients: Optional[Sequence[float] | np.ndarray] = None,
        clamp: bool = True,
        sigma_bound: Optional[float] = None,
    ) -> trimesh.Trimesh:
        """Synthesize a 3D surface mesh for PCA coefficients ``b``."""
        verts = self.synthesize_vertices(coefficients, clamp=clamp, sigma_bound=sigma_bound)
        return trimesh.Trimesh(vertices=verts, faces=self.reference_faces.copy(), process=False)

    def project(
        self,
        vertices: np.ndarray,
        n_modes: Optional[int] = None,
        align_rigidly: bool = True,
        clamp: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project corresponded (N, 3) vertices onto the SSM to estimate PCA coefficients.

        Returns (coefficients, reconstructed_vertices_in_ssm_frame).
        """
        verts = np.asarray(vertices, dtype=np.float64)
        if verts.shape != (self.num_vertices, 3):
            raise ValueError(
                f"Expected ({self.num_vertices}, 3) corresponded vertices, got {verts.shape}."
            )
        mean_v = self.get_mean_vertices()
        if align_rigidly:
            mat, _ = compute_rigid_alignment_kabsch(
                verts, mean_v, allow_scaling=self.gpa_normalize_scale
            )
            aligned_v = (verts @ mat[:3, :3].T) + mat[:3, 3]
        else:
            aligned_v = verts

        m = self.num_modes if n_modes is None else min(int(n_modes), self.num_modes)
        diff = aligned_v.reshape(-1) - self.mean_shape
        b = self.components[:, :m].T @ diff
        if clamp:
            b = self.clamp_coefficients(b)
        recon = self.synthesize_vertices(b, clamp=False)
        return b, recon

    def mode_variation_meshes(
        self,
        mode_index: int,
        sigma_levels: Sequence[float] = (-3.0, 0.0, 3.0),
    ) -> List[Tuple[float, trimesh.Trimesh]]:
        """Generate meshes along a single principal mode at specified standard deviations."""
        if not (0 <= mode_index < self.num_modes):
            raise IndexError(f"mode_index {mode_index} out of range [0, {self.num_modes}).")
        std = float(np.sqrt(max(self.eigenvalues[mode_index], 0.0)))
        out: List[Tuple[float, trimesh.Trimesh]] = []
        for s in sigma_levels:
            b = np.zeros(self.num_modes, dtype=np.float64)
            b[mode_index] = float(s) * std
            out.append((float(s), self.synthesize_mesh(b, clamp=False)))
        return out

    @classmethod
    def fit_from_corresponded_shapes(
        cls,
        bone_name: str,
        corresponded_shapes: np.ndarray,
        reference_mesh: trimesh.Trimesh,
        gpa_normalize_scale: bool = False,
        gpa_max_iter: int = 50,
        gpa_tol: float = 1e-6,
        variance_threshold: Optional[float] = None,
        max_modes: Optional[int] = None,
        coeff_sigma_bound: float = 3.0,
        training_metadata: Optional[Dict[str, Any]] = None,
        coordinate_system: Optional[Dict[str, Any]] = None,
    ) -> Tuple["StatisticalShapeModel", GPAResult]:
        """Run GPA and SVD-PCA on corresponded shape array (M, N, 3)."""
        mean_anatomical_centroid = np.mean(np.asarray(corresponded_shapes, dtype=np.float64), axis=(0, 1))
        gpa = generalized_procrustes_analysis(
            corresponded_shapes,
            normalize_scale=gpa_normalize_scale,
            max_iter=gpa_max_iter,
            tol=gpa_tol,
        )
        m_samples, n_verts, _ = gpa.aligned_shapes.shape
        x_mat = gpa.aligned_shapes.reshape(m_samples, 3 * n_verts)
        mean_flat = gpa.mean_shape.reshape(3 * n_verts)
        x_centered = x_mat - mean_flat

        # Economy SVD avoids forming a (3N x 3N) covariance matrix
        _, singular_vals, vt = np.linalg.svd(x_centered, full_matrices=False)
        eigenvalues = (singular_vals ** 2) / max(m_samples - 1, 1)

        # Discard numerically zero modes beyond rank (M - 1)
        valid_rank = min(len(eigenvalues), max(m_samples - 1, 1))
        eigenvalues = eigenvalues[:valid_rank]
        components = vt[:valid_rank].T

        total_var = float(np.sum(eigenvalues))
        if total_var <= 1e-15:
            explained_ratio = np.zeros_like(eigenvalues)
        else:
            explained_ratio = eigenvalues / total_var

        k = valid_rank
        if variance_threshold is not None and total_var > 1e-15:
            cum = np.cumsum(explained_ratio)
            k = min(int(np.searchsorted(cum, variance_threshold, side="left")) + 1, valid_rank)
        if max_modes is not None:
            k = min(k, int(max_modes))
        k = max(1, k)

        meta = dict(training_metadata or {})
        meta.update(
            {
                "num_training_shapes": int(m_samples),
                "num_vertices": int(n_verts),
                "num_modes_retained": int(k),
                "gpa_iterations": int(gpa.iterations),
                "gpa_converged": bool(gpa.converged),
                "total_variance": total_var,
            }
        )

        ssm = cls(
            bone_name=bone_name,
            mean_shape=mean_flat,
            components=components[:, :k],
            eigenvalues=eigenvalues[:k],
            explained_variance_ratio=explained_ratio[:k],
            reference_vertices=np.asarray(reference_mesh.vertices, dtype=np.float64),
            reference_faces=np.asarray(reference_mesh.faces, dtype=np.int64),
            gpa_normalize_scale=gpa_normalize_scale,
            coeff_sigma_bound=coeff_sigma_bound,
            mean_anatomical_centroid=mean_anatomical_centroid,
            training_metadata=meta,
            coordinate_system=coordinate_system,
        )
        return ssm, gpa

    @classmethod
    def fit_from_meshes(
        cls,
        bone_name: str,
        meshes: Sequence[trimesh.Trimesh],
        mesh_names: Optional[Sequence[str]] = None,
        correspondence_method: str = "icp_rbf",
        gpa_normalize_scale: bool = False,
        gpa_max_iter: int = 50,
        gpa_tol: float = 1e-6,
        variance_threshold: Optional[float] = None,
        max_modes: Optional[int] = None,
        coeff_sigma_bound: float = 3.0,
        max_acceptable_correspondence_error_mm: float = 4.0,
        seed: int = 42,
    ) -> Tuple["StatisticalShapeModel", Dict[str, Any]]:
        """Full SSM training pipeline: correspondence -> GPA -> PCA."""
        ref_mesh, corr_results = establish_correspondence(
            meshes=meshes,
            mesh_names=mesh_names,
            method=correspondence_method,
            max_acceptable_mean_error_mm=max_acceptable_correspondence_error_mm,
            seed=seed,
        )
        corresponded_arr = np.stack([r.registered_vertices for r in corr_results], axis=0)
        corr_summary = [
            {
                "mesh_name": r.mesh_name,
                "mean_surface_error_mm": r.mean_surface_error_mm,
                "max_surface_error_mm": r.max_surface_error_mm,
                "rmse_mm": r.rmse_mm,
                "is_acceptable": r.is_acceptable,
                "method": r.method,
                "warning": r.warning,
            }
            for r in corr_results
        ]

        ssm, gpa = cls.fit_from_corresponded_shapes(
            bone_name=bone_name,
            corresponded_shapes=corresponded_arr,
            reference_mesh=ref_mesh,
            gpa_normalize_scale=gpa_normalize_scale,
            gpa_max_iter=gpa_max_iter,
            gpa_tol=gpa_tol,
            variance_threshold=variance_threshold,
            max_modes=max_modes,
            coeff_sigma_bound=coeff_sigma_bound,
            training_metadata={
                "correspondence_method": correspondence_method,
                "correspondence_diagnostics": corr_summary,
            },
        )
        diagnostics = {
            "correspondence": corr_summary,
            "gpa_iterations": gpa.iterations,
            "gpa_converged": gpa.converged,
            "gpa_rms_history": gpa.rms_change_history,
            "num_modes": ssm.num_modes,
            "explained_variance_ratio": ssm.explained_variance_ratio.tolist(),
            "cumulative_variance_ratio": ssm.cumulative_variance_ratio.tolist(),
        }
        return ssm, diagnostics

    def save(self, path: Path | str) -> Path:
        """Save SSM parameters and metadata safely using compressed NPZ (no pickle)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            format_version=np.array(SSM_FORMAT_VERSION),
            bone_name=np.array(self.bone_name),
            mean_shape=self.mean_shape,
            components=self.components,
            eigenvalues=self.eigenvalues,
            explained_variance_ratio=self.explained_variance_ratio,
            reference_vertices=self.reference_vertices,
            reference_faces=self.reference_faces,
            gpa_normalize_scale=np.array(int(self.gpa_normalize_scale)),
            coeff_sigma_bound=np.array(self.coeff_sigma_bound),
            mean_anatomical_centroid=self.mean_anatomical_centroid,
            training_metadata_json=np.array(json.dumps(self.training_metadata)),
            coordinate_system_json=np.array(json.dumps(self.coordinate_system)),
        )
        logger.info("Saved %s SSM (%d vertices, %d modes) to %s", self.bone_name, self.num_vertices, self.num_modes, p)
        return p

    @classmethod
    def load(cls, path: Path | str, expected_bone: Optional[str] = None) -> "StatisticalShapeModel":
        """Load an SSM from an NPZ file with compatibility validation (allow_pickle=False)."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"SSM model file not found: {p}")

        with np.load(str(p), allow_pickle=False) as data:
            required = {
                "format_version",
                "bone_name",
                "mean_shape",
                "components",
                "eigenvalues",
                "explained_variance_ratio",
                "reference_vertices",
                "reference_faces",
            }
            missing = required - set(data.files)
            if missing:
                raise ValueError(f"Invalid SSM file '{p}'; missing arrays: {sorted(missing)}")

            version = str(data["format_version"].item())
            if version.split(".")[0] != SSM_FORMAT_VERSION.split(".")[0]:
                raise ValueError(f"Incompatible SSM major version '{version}' (expected '{SSM_FORMAT_VERSION}').")

            bone_name = str(data["bone_name"].item()).lower()
            if expected_bone is not None and bone_name != expected_bone.lower():
                raise ValueError(f"SSM bone mismatch in '{p}': expected '{expected_bone}', found '{bone_name}'.")

            gpa_norm = bool(int(data["gpa_normalize_scale"].item())) if "gpa_normalize_scale" in data else False
            sigma_bound = float(data["coeff_sigma_bound"].item()) if "coeff_sigma_bound" in data else 3.0
            centroid = data["mean_anatomical_centroid"] if "mean_anatomical_centroid" in data else None
            meta = json.loads(str(data["training_metadata_json"].item())) if "training_metadata_json" in data else {}
            coord = json.loads(str(data["coordinate_system_json"].item())) if "coordinate_system_json" in data else {}

            return cls(
                bone_name=bone_name,
                mean_shape=data["mean_shape"],
                components=data["components"],
                eigenvalues=data["eigenvalues"],
                explained_variance_ratio=data["explained_variance_ratio"],
                reference_vertices=data["reference_vertices"],
                reference_faces=data["reference_faces"],
                gpa_normalize_scale=gpa_norm,
                coeff_sigma_bound=sigma_bound,
                mean_anatomical_centroid=centroid,
                training_metadata=meta,
                coordinate_system=coord,
            )
