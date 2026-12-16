"""Two-phase coarse-to-fine 2D-3D registration and 3D knee bone reconstruction.

Methodology informed by:
    - Nolte et al. (2023), BioMedical Engineering OnLine (contour & intensity-gradient
      similarity with bounded L-BFGS-B optimization over SSM modes).
    - Lu et al. (2021), Frontiers in Bioengineering and Biotechnology (two-phase
      coarse-to-fine pose + shape optimization with Weighted Edge-Matching Score).

Important Scientific Notes:
    - All 3D shape deformations are strictly constrained within the trained SSM(s).
    - Single-view (e.g., AP-only) reconstruction is explicitly flagged as
      mathematically underconstrained along the out-of-plane depth/rotation axes.
    - Missing lateral views and uncalibrated imaging geometries are never fabricated.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import trimesh
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

from src.config import (
    DRRConfig,
    ImageProcessingConfig,
    LossWeightsConfig,
    OptimizationConfig,
)
from src.coordinate_frames import ModelToProjectionTransform
from src.drr import DRRRenderer, DRRResult, ProjectionGeometry
from src.image_processing import (
    ProcessedXRay,
    compute_gradients,
    gradient_correlation_loss,
    normalize_intensity,
    preprocess_xray,
)
from src.mesh_utils import transform_mesh, voxelize_meshes
from src.ssm import StatisticalShapeModel

logger = logging.getLogger(__name__)


@dataclass
class BonePose:
    """6-DOF rigid pose in anatomical coordinates (mm and degrees, XYZ Euler)."""

    translation_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_array(self) -> np.ndarray:
        return np.array([*self.translation_mm, *self.rotation_deg], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: Sequence[float]) -> "BonePose":
        a = [float(x) for x in arr]
        if len(a) != 6:
            raise ValueError(f"Expected 6 pose values, got {len(a)}.")
        return cls(
            translation_mm=(a[0], a[1], a[2]),
            rotation_deg=(a[3], a[4], a[5]),
        )


@dataclass
class PhaseResult:
    """Summary of one optimization phase (Phase 1 coarse or Phase 2 fine)."""

    phase_name: str
    initial_loss: float
    final_loss: float
    num_iterations: int
    num_evaluations: int
    elapsed_seconds: float
    converged: bool
    message: str
    saturated_bounds: List[str] = field(default_factory=list)
    poses: Dict[str, BonePose] = field(default_factory=dict)
    pca_coefficients: Dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class ReconstructionResult:
    """Complete output of 2D-3D knee bone reconstruction."""

    reconstructed_meshes: Dict[str, trimesh.Trimesh]
    optimized_poses: Dict[str, BonePose]
    optimized_coefficients: Dict[str, np.ndarray]
    phase1_result: PhaseResult
    phase2_result: PhaseResult
    final_loss: float
    reconstructed_drrs: Dict[str, DRRResult]
    target_features: Dict[str, ProcessedXRay]
    history: List[Dict[str, Any]]
    is_underconstrained: bool
    warnings: List[str] = field(default_factory=list)

    def save_history(self, output_dir: Path | str) -> Tuple[Path, Path]:
        """Save optimization convergence history to CSV and JSON."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        csv_path = out / "optimization_history.csv"
        json_path = out / "optimization_history.json"

        df = pd.DataFrame(self.history)
        df.to_csv(csv_path, index=False)

        payload = {
            "final_loss": self.final_loss,
            "is_underconstrained": self.is_underconstrained,
            "warnings": self.warnings,
            "optimized_poses": {k: asdict(v) for k, v in self.optimized_poses.items()},
            "optimized_coefficients": {k: v.tolist() for k, v in self.optimized_coefficients.items()},
            "phase1": {
                "initial_loss": self.phase1_result.initial_loss,
                "final_loss": self.phase1_result.final_loss,
                "num_iterations": self.phase1_result.num_iterations,
                "num_evaluations": self.phase1_result.num_evaluations,
                "elapsed_seconds": self.phase1_result.elapsed_seconds,
                "converged": self.phase1_result.converged,
                "message": self.phase1_result.message,
                "saturated_bounds": self.phase1_result.saturated_bounds,
            },
            "phase2": {
                "initial_loss": self.phase2_result.initial_loss,
                "final_loss": self.phase2_result.final_loss,
                "num_iterations": self.phase2_result.num_iterations,
                "num_evaluations": self.phase2_result.num_evaluations,
                "elapsed_seconds": self.phase2_result.elapsed_seconds,
                "converged": self.phase2_result.converged,
                "message": self.phase2_result.message,
                "saturated_bounds": self.phase2_result.saturated_bounds,
            },
            "history": self.history,
        }
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return csv_path, json_path


class KneeReconstructor:
    """Two-phase coarse-to-fine 2D-3D SSM-based knee reconstruction engine."""

    TRANS_SCALE_MM = 10.0
    ROT_SCALE_DEG = 10.0

    def __init__(
        self,
        femur_ssm: Optional[StatisticalShapeModel] = None,
        tibia_ssm: Optional[StatisticalShapeModel] = None,
        drr_config: Optional[DRRConfig] = None,
        img_config: Optional[ImageProcessingConfig] = None,
        opt_config: Optional[OptimizationConfig] = None,
        model_to_projection_transform: Optional[ModelToProjectionTransform] = None,
    ) -> None:
        if femur_ssm is None and tibia_ssm is None:
            raise ValueError("At least one SSM (femur_ssm or tibia_ssm) must be provided.")

        self.ssms: Dict[str, StatisticalShapeModel] = {}
        if femur_ssm is not None:
            self.ssms["femur"] = femur_ssm
        if tibia_ssm is not None:
            self.ssms["tibia"] = tibia_ssm

        self.drr_config = drr_config or DRRConfig()
        self.img_config = img_config or ImageProcessingConfig()
        self.opt_config = opt_config or OptimizationConfig()
        self.model_to_projection_transform = model_to_projection_transform
        self.renderer = DRRRenderer(self.drr_config)

    def _prepare_target_views(
        self,
        ap_image: Optional[np.ndarray | Path | str | ProcessedXRay],
        ap_geometry: Optional[ProjectionGeometry],
        lateral_image: Optional[np.ndarray | Path | str | ProcessedXRay],
        lateral_geometry: Optional[ProjectionGeometry],
        drr_size: Tuple[int, int],
    ) -> Tuple[Dict[str, ProcessedXRay], Dict[str, ProjectionGeometry], List[str]]:
        """Preprocess provided target views at the requested resolution."""
        targets: Dict[str, ProcessedXRay] = {}
        geoms: Dict[str, ProjectionGeometry] = {}
        warnings: List[str] = []

        if ap_image is None and lateral_image is None:
            raise ValueError("At least one target radiograph (ap_image or lateral_image) is required.")

        phase_img_cfg = ImageProcessingConfig(
            target_size=(drr_size[1], drr_size[0]),  # (H, W)
            clahe_clip_limit=self.img_config.clahe_clip_limit,
            clahe_tile_grid_size=self.img_config.clahe_tile_grid_size,
            denoise_method=self.img_config.denoise_method,
            gaussian_sigma=self.img_config.gaussian_sigma,
            median_kernel_size=self.img_config.median_kernel_size,
            canny_low_threshold=self.img_config.canny_low_threshold,
            canny_high_threshold=self.img_config.canny_high_threshold,
            canny_auto=self.img_config.canny_auto,
            morph_kernel_size=self.img_config.morph_kernel_size,
            min_contour_points=max(6, self.img_config.min_contour_points // 2),
        )

        if ap_image is not None:
            if ap_geometry is None:
                raise ValueError("ap_geometry must be provided whenever ap_image is supplied.")
            raw_ap = ap_image.original if isinstance(ap_image, ProcessedXRay) else ap_image
            ap_roi = ap_image.roi_box if isinstance(ap_image, ProcessedXRay) else None
            targets["AP"] = preprocess_xray(raw_ap, config=phase_img_cfg, roi_box=ap_roi)
            geoms["AP"] = ap_geometry.with_resolution(width=drr_size[0], height=drr_size[1])
            if not ap_geometry.config.is_calibrated:
                warnings.append(
                    "AP projection geometry is marked uncalibrated; 3D scale/depth depends on assumed geometry."
                )

        if lateral_image is not None:
            if lateral_geometry is None:
                raise ValueError("lateral_geometry must be provided whenever lateral_image is supplied.")
            raw_lat = lateral_image.original if isinstance(lateral_image, ProcessedXRay) else lateral_image
            lat_roi = lateral_image.roi_box if isinstance(lateral_image, ProcessedXRay) else None
            targets["Lateral"] = preprocess_xray(raw_lat, config=phase_img_cfg, roi_box=lat_roi)
            geoms["Lateral"] = lateral_geometry.with_resolution(width=drr_size[0], height=drr_size[1])
            if not lateral_geometry.config.is_calibrated:
                warnings.append(
                    "Lateral projection geometry is marked uncalibrated; 3D alignment depends on assumed geometry."
                )

        if len(targets) == 1:
            only_view = next(iter(targets.keys()))
            warnings.append(
                f"Single-view ({only_view}-only) reconstruction is mathematically underconstrained "
                "for out-of-plane depth and rotation."
            )

        return targets, geoms, warnings

    def _compute_view_loss(
        self,
        drr_img: np.ndarray,
        target: ProcessedXRay,
        weights: LossWeightsConfig,
        blur_sigma: float,
    ) -> Dict[str, float]:
        """Compute smooth, numerically well-behaved 2D image similarity losses."""
        drr_norm = normalize_intensity(drr_img, percentile_clip=None)
        if float(np.max(drr_norm)) < 1e-6:
            return {
                "contour": 1.0,
                "edge": 1.0,
                "gradient": 1.0,
                "weighted_sum": weights.w_contour + weights.w_edge + weights.w_gradient,
            }

        ksize = int(2 * np.ceil(2.5 * blur_sigma) + 1)
        drr_smooth = cv2.GaussianBlur(drr_norm, (ksize, ksize), sigmaX=blur_sigma)
        tgt_smooth = cv2.GaussianBlur(target.denoised, (ksize, ksize), sigmaX=blur_sigma)

        gx_d, gy_d, gmag_d = compute_gradients(drr_smooth)
        gx_t, gy_t, _ = compute_gradients(tgt_smooth)

        # 1. Smooth gradient-weighted contour distance (differentiable-friendly for FD L-BFGS-B)
        h, w = drr_norm.shape
        diag = float(np.hypot(h, w))
        g_sum = float(np.sum(gmag_d))
        if g_sum > 1e-6:
            l_fwd = float(np.sum(gmag_d * target.distance_transform) / (g_sum * max(diag, 1e-6)))
        else:
            l_fwd = 1.0

        drr_edges = gmag_d > 0.22
        if np.any(drr_edges):
            drr_dt = distance_transform_edt(~drr_edges).astype(np.float32)
            t_mask = target.edges.astype(bool)
            l_bwd = (
                float(np.mean(drr_dt[t_mask]) / max(diag, 1e-6))
                if np.any(t_mask)
                else l_fwd
            )
            # 2. Smooth Weighted Edge-Matching Loss (Lu et al., 2021)
            t_weights = target.edge_weights[t_mask] if np.any(t_mask) else np.ones(1, dtype=np.float32)
            w_sum = max(float(np.sum(t_weights)), 1e-6)
            sigma_px = max(2.5, 2.0 * blur_sigma)
            wems = float(
                np.sum(t_weights * np.exp(-0.5 * (drr_dt[t_mask] / sigma_px) ** 2)) / w_sum
            ) if np.any(t_mask) else 0.0
            l_edge = float(np.clip(1.0 - wems, 0.0, 1.0))
        else:
            l_bwd = 1.0
            l_edge = 1.0

        l_contour = 0.5 * (l_fwd + l_bwd)

        # 3. Gradient correlation loss (Nolte et al., 2023)
        l_gradient = gradient_correlation_loss(gx_t, gy_t, gx_d, gy_d)

        weighted = (
            weights.w_contour * l_contour
            + weights.w_edge * l_edge
            + weights.w_gradient * l_gradient
        )
        return {
            "contour": float(l_contour),
            "edge": float(l_edge),
            "gradient": float(l_gradient),
            "weighted_sum": float(weighted),
        }

    def _pack_parameters(
        self,
        bone_names: Sequence[str],
        poses: Dict[str, BonePose],
        coeffs: Dict[str, np.ndarray],
        n_modes_per_bone: Dict[str, int],
        anchor_poses: Optional[Dict[str, BonePose]] = None,
    ) -> Tuple[np.ndarray, List[Tuple[float, float]], List[str]]:
        """Pack pose and PCA coefficients into a normalized vector for L-BFGS-B."""
        vec: List[float] = []
        bounds: List[Tuple[float, float]] = []
        labels: List[str] = []

        t_bounds = self.opt_config.translation_bounds_mm
        r_bounds = self.opt_config.rotation_bounds_deg
        sigma_b = self.opt_config.coeff_sigma_bound

        for bone in bone_names:
            pose = poses[bone]
            anchor = anchor_poses[bone] if anchor_poses and bone in anchor_poses else BonePose()
            for ax_idx, ax_name in enumerate(("tx", "ty", "tz")):
                vec.append(pose.translation_mm[ax_idx] / self.TRANS_SCALE_MM)
                lo, hi = t_bounds[ax_idx]
                a_val = anchor.translation_mm[ax_idx]
                bounds.append(((a_val + lo) / self.TRANS_SCALE_MM, (a_val + hi) / self.TRANS_SCALE_MM))
                labels.append(f"{bone}_{ax_name}_mm")

            for ax_idx, ax_name in enumerate(("rx", "ry", "rz")):
                vec.append(pose.rotation_deg[ax_idx] / self.ROT_SCALE_DEG)
                lo, hi = r_bounds[ax_idx]
                a_val = anchor.rotation_deg[ax_idx]
                bounds.append(((a_val + lo) / self.ROT_SCALE_DEG, (a_val + hi) / self.ROT_SCALE_DEG))
                labels.append(f"{bone}_{ax_name}_deg")

            k = n_modes_per_bone[bone]
            ssm = self.ssms[bone]
            stds = np.sqrt(np.maximum(ssm.eigenvalues[:k], 1e-12))
            b_init = np.zeros(k, dtype=np.float64)
            if bone in coeffs and len(coeffs[bone]) > 0:
                m_copy = min(k, len(coeffs[bone]))
                b_init[:m_copy] = coeffs[bone][:m_copy]
            for m_idx in range(k):
                vec.append(float(b_init[m_idx] / stds[m_idx]))
                bounds.append((-sigma_b, sigma_b))
                labels.append(f"{bone}_b{m_idx + 1}")

        return np.asarray(vec, dtype=np.float64), bounds, labels

    def _unpack_parameters(
        self,
        theta: np.ndarray,
        bone_names: Sequence[str],
        n_modes_per_bone: Dict[str, int],
    ) -> Tuple[Dict[str, BonePose], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Unpack normalized vector into BonePose, physical PCA coeffs, and sigma-normalized coeffs."""
        poses: Dict[str, BonePose] = {}
        coeffs: Dict[str, np.ndarray] = {}
        norm_coeffs: Dict[str, np.ndarray] = {}

        idx = 0
        for bone in bone_names:
            t = theta[idx : idx + 3] * self.TRANS_SCALE_MM
            r = theta[idx + 3 : idx + 6] * self.ROT_SCALE_DEG
            idx += 6
            poses[bone] = BonePose(
                translation_mm=(float(t[0]), float(t[1]), float(t[2])),
                rotation_deg=(float(r[0]), float(r[1]), float(r[2])),
            )
            k = n_modes_per_bone[bone]
            ssm = self.ssms[bone]
            stds = np.sqrt(np.maximum(ssm.eigenvalues[:k], 1e-12))
            z = theta[idx : idx + k]
            idx += k
            norm_coeffs[bone] = z.copy()
            coeffs[bone] = z * stds

        return poses, coeffs, norm_coeffs

    def _synthesize_posed_meshes(
        self,
        bone_names: Sequence[str],
        poses: Dict[str, BonePose],
        coeffs: Dict[str, np.ndarray],
    ) -> Dict[str, trimesh.Trimesh]:
        meshes: Dict[str, trimesh.Trimesh] = {}
        for bone in bone_names:
            base = self.ssms[bone].synthesize_mesh(coeffs[bone], clamp=True)
            if self.model_to_projection_transform is not None:
                # GPA-centered SSM means omit the original per-bone origin.
                # Reinsert it before applying the same model-to-world mapping
                # so the shared mapping preserves the paired centroid offset.
                base.apply_translation(self.ssms[bone].mean_anatomical_centroid)
                base = self.model_to_projection_transform.transform_mesh(base)
            pose = poses[bone]
            meshes[bone] = transform_mesh(
                base,
                translation_mm=pose.translation_mm,
                rotation_deg=pose.rotation_deg,
            )
        return meshes

    def _run_phase(
        self,
        phase_name: str,
        bone_names: Sequence[str],
        init_poses: Dict[str, BonePose],
        init_coeffs: Dict[str, np.ndarray],
        prior_poses: Dict[str, BonePose],
        n_modes_per_bone: Dict[str, int],
        targets: Dict[str, ProcessedXRay],
        geoms: Dict[str, ProjectionGeometry],
        voxel_spacing_mm: Tuple[float, float, float],
        weights: LossWeightsConfig,
        max_iter: int,
        blur_sigma: float,
        fd_step: float,
        history: List[Dict[str, Any]],
    ) -> PhaseResult:
        """Execute a single bounded L-BFGS-B optimization phase."""
        x0, bounds, labels = self._pack_parameters(
            bone_names, init_poses, init_coeffs, n_modes_per_bone, anchor_poses=prior_poses
        )

        # Anchor pose prior in normalized units
        prior_pose_vec = {
            b: np.concatenate(
                [
                    np.asarray(prior_poses[b].translation_mm) / self.TRANS_SCALE_MM,
                    np.asarray(prior_poses[b].rotation_deg) / self.ROT_SCALE_DEG,
                ]
            )
            for b in bone_names
        }

        eval_counter = {"n": 0}
        t_start = time.perf_counter()

        def objective(theta: np.ndarray) -> float:
            eval_counter["n"] += 1
            poses, coeffs, norm_coeffs = self._unpack_parameters(
                theta, bone_names, n_modes_per_bone
            )
            meshes_dict = self._synthesize_posed_meshes(bone_names, poses, coeffs)
            mesh_list = [meshes_dict[b] for b in bone_names]
            vol = voxelize_meshes(
                meshes=mesh_list,
                spacing_mm=voxel_spacing_mm,
                padding_mm=self.drr_config.volume_padding_mm,
                bone_attenuations=[self.drr_config.bone_attenuation] * len(mesh_list),
                background_attenuation=self.drr_config.background_attenuation,
            )

            view_losses: Dict[str, Dict[str, float]] = {}
            total_img_loss = 0.0
            for vname, geom in geoms.items():
                drr_res = self.renderer.render_volume(
                    vol,
                    geom,
                    ray_step_mm=max(voxel_spacing_mm),
                )
                vl = self._compute_view_loss(drr_res.image, targets[vname], weights, blur_sigma)
                view_losses[vname] = vl
                total_img_loss += vl["weighted_sum"]
            total_img_loss /= float(len(geoms))

            # Shape regularization: mean squared standardized PCA coefficients
            shape_penalties = [float(np.mean(nc ** 2)) for nc in norm_coeffs.values() if len(nc) > 0]
            l_shape = float(np.mean(shape_penalties)) if shape_penalties else 0.0

            # Pose regularization: weak deviation penalty around prior pose
            pose_penalties = []
            pose_deviations: Dict[str, np.ndarray] = {}
            for b in bone_names:
                p_vec = np.concatenate(
                    [
                        np.asarray(poses[b].translation_mm) / self.TRANS_SCALE_MM,
                        np.asarray(poses[b].rotation_deg) / self.ROT_SCALE_DEG,
                    ]
                )
                deviation = p_vec - prior_pose_vec[b]
                pose_deviations[b] = deviation
                pose_penalties.append(float(np.mean(deviation ** 2)))
            l_pose = float(np.mean(pose_penalties))
            if "femur" in pose_deviations and "tibia" in pose_deviations:
                # Penalize relative drift while leaving the image objective free
                # to change the joint gap; this is a soft paired-pose prior.
                l_joint = float(np.mean((pose_deviations["femur"] - pose_deviations["tibia"]) ** 2))
            else:
                l_joint = 0.0

            total_loss = (
                total_img_loss + weights.w_shape * l_shape + weights.w_pose * l_pose
                + weights.w_joint * l_joint
            )
            if not np.isfinite(total_loss):
                logger.warning("%s evaluation %d produced non-finite loss.", phase_name, eval_counter["n"])
                total_loss = 1e6

            mean_contour = float(np.mean([v["contour"] for v in view_losses.values()]))
            mean_edge = float(np.mean([v["edge"] for v in view_losses.values()]))
            mean_grad = float(np.mean([v["gradient"] for v in view_losses.values()]))

            record: Dict[str, Any] = {
                "phase": phase_name,
                "eval": eval_counter["n"],
                "total_loss": float(total_loss),
                "l_contour": mean_contour,
                "l_edge": mean_edge,
                "l_gradient": mean_grad,
                "l_shape": l_shape,
                "l_pose": l_pose,
                "l_joint": l_joint,
                "elapsed_s": float(time.perf_counter() - t_start),
            }
            for b in bone_names:
                record[f"{b}_tx"] = poses[b].translation_mm[0]
                record[f"{b}_ty"] = poses[b].translation_mm[1]
                record[f"{b}_tz"] = poses[b].translation_mm[2]
                record[f"{b}_rx"] = poses[b].rotation_deg[0]
                record[f"{b}_ry"] = poses[b].rotation_deg[1]
                record[f"{b}_rz"] = poses[b].rotation_deg[2]
            history.append(record)
            return float(total_loss)

        initial_loss = objective(x0)
        logger.info("%s starting | initial_loss=%.5f | params=%d", phase_name, initial_loss, len(x0))

        opt_res = minimize(
            objective,
            x0=x0,
            method=self.opt_config.method,
            bounds=bounds,
            options={
                "maxiter": int(max_iter),
                "ftol": float(self.opt_config.ftol),
                "gtol": float(self.opt_config.gtol),
                "eps": float(fd_step),
            },
        )

        elapsed = float(time.perf_counter() - t_start)
        best_poses, best_coeffs, _ = self._unpack_parameters(opt_res.x, bone_names, n_modes_per_bone)

        saturated: List[str] = []
        for val, (lo, hi), lbl in zip(opt_res.x, bounds, labels):
            if abs(val - lo) < 1e-3 or abs(val - hi) < 1e-3:
                saturated.append(lbl)
        if saturated:
            logger.warning("%s bound saturation detected on: %s", phase_name, saturated)

        logger.info(
            "%s finished | final_loss=%.5f | nit=%d | nfev=%d | time=%.2fs | success=%s",
            phase_name,
            float(opt_res.fun),
            int(getattr(opt_res, "nit", 0)),
            int(getattr(opt_res, "nfev", eval_counter["n"])),
            elapsed,
            bool(opt_res.success),
        )

        return PhaseResult(
            phase_name=phase_name,
            initial_loss=float(initial_loss),
            final_loss=float(opt_res.fun),
            num_iterations=int(getattr(opt_res, "nit", 0)),
            num_evaluations=int(getattr(opt_res, "nfev", eval_counter["n"])),
            elapsed_seconds=elapsed,
            converged=bool(opt_res.success),
            message=str(opt_res.message),
            saturated_bounds=saturated,
            poses=best_poses,
            pca_coefficients=best_coeffs,
        )

    def reconstruct(
        self,
        ap_image: Optional[np.ndarray | Path | str | ProcessedXRay] = None,
        ap_geometry: Optional[ProjectionGeometry] = None,
        lateral_image: Optional[np.ndarray | Path | str | ProcessedXRay] = None,
        lateral_geometry: Optional[ProjectionGeometry] = None,
        initial_poses: Optional[Dict[str, BonePose]] = None,
        initial_coefficients: Optional[Dict[str, np.ndarray]] = None,
    ) -> ReconstructionResult:
        """Run two-phase coarse-to-fine 2D-3D reconstruction."""
        bone_names = list(self.ssms.keys())
        mapping_verified = bool(
            self.model_to_projection_transform
            and self.model_to_projection_transform.verified_for_physical_projection
        )
        unready = [
            b for b in bone_names
            if not self.ssms[b].has_verified_physical_frame and not mapping_verified
        ]
        if unready:
            raise ValueError(
                "Physical X-ray reconstruction requires verified millimetre units and anatomical axes; "
                f"coordinate frame is unverified for: {', '.join(unready)}."
            )
        poses_init: Dict[str, BonePose] = {}
        for b in bone_names:
            if initial_poses and b in initial_poses:
                poses_init[b] = initial_poses[b]
            else:
                # When a model-to-world mapping is configured, its translation
                # is already part of the synthesized mesh coordinates.
                c = (
                    np.zeros(3, dtype=np.float64)
                    if self.model_to_projection_transform is not None
                    else self.ssms[b].mean_anatomical_centroid
                )
                poses_init[b] = BonePose(translation_mm=(float(c[0]), float(c[1]), float(c[2])))
        coeffs_init: Dict[str, np.ndarray] = {
            b: (
                np.asarray(initial_coefficients[b], dtype=np.float64)
                if initial_coefficients and b in initial_coefficients
                else np.zeros(0, dtype=np.float64)
            )
            for b in bone_names
        }

        history: List[Dict[str, Any]] = []
        warnings: List[str] = []

        # -------------------- Phase 1: Coarse Reconstruction --------------------
        p1_targets, p1_geoms, p1_warns = self._prepare_target_views(
            ap_image, ap_geometry, lateral_image, lateral_geometry,
            drr_size=self.opt_config.phase1_drr_size,
        )
        warnings.extend(p1_warns)

        p1_modes = {
            b: min(self.opt_config.phase1_n_modes, self.ssms[b].num_modes)
            for b in bone_names
        }
        p1_res = self._run_phase(
            phase_name="phase1_coarse",
            bone_names=bone_names,
            init_poses=poses_init,
            init_coeffs=coeffs_init,
            prior_poses=poses_init,
            n_modes_per_bone=p1_modes,
            targets=p1_targets,
            geoms=p1_geoms,
            voxel_spacing_mm=self.opt_config.phase1_voxel_spacing_mm,
            weights=self.opt_config.phase1_weights,
            max_iter=self.opt_config.phase1_max_iter,
            blur_sigma=1.8,
            fd_step=self.opt_config.phase1_fd_step,
            history=history,
        )

        # -------------------- Phase 2: Fine Reconstruction ----------------------
        p2_targets, p2_geoms, _ = self._prepare_target_views(
            ap_image, ap_geometry, lateral_image, lateral_geometry,
            drr_size=self.opt_config.phase2_drr_size,
        )
        p2_modes = {
            b: min(self.opt_config.phase2_n_modes, self.ssms[b].num_modes)
            for b in bone_names
        }
        p2_res = self._run_phase(
            phase_name="phase2_fine",
            bone_names=bone_names,
            init_poses=p1_res.poses,
            init_coeffs=p1_res.pca_coefficients,
            prior_poses=poses_init,
            n_modes_per_bone=p2_modes,
            targets=p2_targets,
            geoms=p2_geoms,
            voxel_spacing_mm=self.opt_config.phase2_voxel_spacing_mm,
            weights=self.opt_config.phase2_weights,
            max_iter=self.opt_config.phase2_max_iter,
            blur_sigma=0.9,
            fd_step=self.opt_config.phase2_fd_step,
            history=history,
        )

        final_meshes = self._synthesize_posed_meshes(
            bone_names, p2_res.poses, p2_res.pca_coefficients
        )

        # Render final high-resolution DRRs matching input view geometries
        final_drrs: Dict[str, DRRResult] = {}
        final_targets: Dict[str, ProcessedXRay] = {}
        mesh_list = [final_meshes[b] for b in bone_names]
        final_vol = voxelize_meshes(
            meshes=mesh_list,
            spacing_mm=self.drr_config.voxel_spacing_mm,
            padding_mm=self.drr_config.volume_padding_mm,
            bone_attenuations=[self.drr_config.bone_attenuation] * len(mesh_list),
            background_attenuation=self.drr_config.background_attenuation,
        )
        if ap_image is not None and ap_geometry is not None:
            final_drrs["AP"] = self.renderer.render_volume(final_vol, ap_geometry)
            raw_ap = ap_image.original if isinstance(ap_image, ProcessedXRay) else ap_image
            ap_roi = ap_image.roi_box if isinstance(ap_image, ProcessedXRay) else None
            ap_cfg = ImageProcessingConfig(
                target_size=(ap_geometry.height, ap_geometry.width),
                clahe_clip_limit=self.img_config.clahe_clip_limit,
                clahe_tile_grid_size=self.img_config.clahe_tile_grid_size,
                denoise_method=self.img_config.denoise_method,
                gaussian_sigma=self.img_config.gaussian_sigma,
                median_kernel_size=self.img_config.median_kernel_size,
                canny_low_threshold=self.img_config.canny_low_threshold,
                canny_high_threshold=self.img_config.canny_high_threshold,
                canny_auto=self.img_config.canny_auto,
                morph_kernel_size=self.img_config.morph_kernel_size,
                min_contour_points=self.img_config.min_contour_points,
            )
            final_targets["AP"] = preprocess_xray(raw_ap, config=ap_cfg, roi_box=ap_roi)
        if lateral_image is not None and lateral_geometry is not None:
            final_drrs["Lateral"] = self.renderer.render_volume(final_vol, lateral_geometry)
            raw_lat = lateral_image.original if isinstance(lateral_image, ProcessedXRay) else lateral_image
            lat_roi = lateral_image.roi_box if isinstance(lateral_image, ProcessedXRay) else None
            lat_cfg = ImageProcessingConfig(
                target_size=(lateral_geometry.height, lateral_geometry.width),
                clahe_clip_limit=self.img_config.clahe_clip_limit,
                clahe_tile_grid_size=self.img_config.clahe_tile_grid_size,
                denoise_method=self.img_config.denoise_method,
                gaussian_sigma=self.img_config.gaussian_sigma,
                median_kernel_size=self.img_config.median_kernel_size,
                canny_low_threshold=self.img_config.canny_low_threshold,
                canny_high_threshold=self.img_config.canny_high_threshold,
                canny_auto=self.img_config.canny_auto,
                morph_kernel_size=self.img_config.morph_kernel_size,
                min_contour_points=self.img_config.min_contour_points,
            )
            final_targets["Lateral"] = preprocess_xray(raw_lat, config=lat_cfg, roi_box=lat_roi)

        return ReconstructionResult(
            reconstructed_meshes=final_meshes,
            optimized_poses=p2_res.poses,
            optimized_coefficients=p2_res.pca_coefficients,
            phase1_result=p1_res,
            phase2_result=p2_res,
            final_loss=p2_res.final_loss,
            reconstructed_drrs=final_drrs,
            target_features=final_targets,
            history=history,
            is_underconstrained=(len(final_targets) < 2),
            warnings=warnings,
        )
