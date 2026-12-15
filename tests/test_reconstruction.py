"""Unit tests for 2D-3D reconstruction parameter packing, bounds, and optimization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DRRConfig, ImageProcessingConfig, OptimizationConfig, ProjectionViewConfig
from src.drr import DRRRenderer, ProjectionGeometry
from src.mesh_utils import transform_mesh
from src.reconstruction import BonePose, KneeReconstructor
from src.ssm import StatisticalShapeModel
from src.synthetic_anatomy import FemurShapeParams, create_procedural_femur


def _build_small_femur_ssm() -> StatisticalShapeModel:
    meshes = [
        create_procedural_femur(
            FemurShapeParams(length_mm=l, condyle_width_mm=w),
            n_rings=14,
            n_theta=14,
        )
        for l, w in ((120.0, 34.0), (132.0, 38.0), (144.0, 42.0), (128.0, 36.0))
    ]
    shapes = np.stack([m.vertices for m in meshes], axis=0)
    ssm, _ = StatisticalShapeModel.fit_from_corresponded_shapes(
        bone_name="femur",
        corresponded_shapes=shapes,
        reference_mesh=meshes[0],
        variance_threshold=0.98,
    )
    return ssm


def test_parameter_packing_bounds_and_invalid_inputs() -> None:
    ssm = _build_small_femur_ssm()
    rec = KneeReconstructor(femur_ssm=ssm)

    poses = {"femur": BonePose(translation_mm=(5.0, -3.0, 2.0), rotation_deg=(4.0, -2.0, 6.0))}
    coeffs = {"femur": np.zeros(ssm.num_modes)}
    modes = {"femur": min(2, ssm.num_modes)}
    x0, bounds, labels = rec._pack_parameters(["femur"], poses, coeffs, modes)
    assert len(x0) == 6 + modes["femur"]
    assert len(bounds) == len(x0)
    assert len(labels) == len(x0)

    up_poses, up_coeffs, _ = rec._unpack_parameters(x0, ["femur"], modes)
    assert np.allclose(up_poses["femur"].translation_mm, [5.0, -3.0, 2.0])
    assert np.allclose(up_poses["femur"].rotation_deg, [4.0, -2.0, 6.0])
    assert len(up_coeffs["femur"]) == modes["femur"]

    # Missing target image should raise ValueError
    try:
        rec.reconstruct()
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when no radiograph is supplied.")

    # No SSM should raise ValueError
    try:
        KneeReconstructor()
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when no SSM is supplied.")


def test_reconstruction_refuses_unverified_physical_coordinate_frame() -> None:
    ssm = _build_small_femur_ssm()
    ssm.coordinate_system = {
        "name": "DU registered coordinate frame",
        "units": "unknown",
        "axes": "unverified",
        "units_verified": False,
        "axes_verified": False,
    }
    rec = KneeReconstructor(femur_ssm=ssm)
    try:
        rec.reconstruct()
    except ValueError as exc:
        assert "requires verified millimetre units and anatomical axes" in str(exc)
    else:
        raise AssertionError("Expected physical reconstruction to reject an unverified coordinate frame.")


def test_two_phase_pose_and_shape_reconstruction_reduces_loss() -> None:
    ssm = _build_small_femur_ssm()
    gt_b = np.array([0.4 * np.sqrt(ssm.eigenvalues[0])])
    gt_mesh_local = ssm.synthesize_mesh(gt_b)
    c = ssm.mean_anatomical_centroid
    gt_mesh = transform_mesh(
        gt_mesh_local,
        translation_mm=(float(c[0]) + 10.0, float(c[1]) - 5.0, float(c[2]) + 6.0),
        rotation_deg=(0.0, 8.0, 0.0),
    )

    ap_geom = ProjectionGeometry(
        ProjectionViewConfig(
            view_name="AP",
            image_width=64,
            image_height=64,
            pixel_spacing_mm=(3.5, 3.5),
            beam_direction=(0.0, -1.0, 0.0),
            is_calibrated=True,
        )
    )
    lat_geom = ProjectionGeometry(
        ProjectionViewConfig(
            view_name="Lateral",
            image_width=64,
            image_height=64,
            pixel_spacing_mm=(3.5, 3.5),
            beam_direction=(-1.0, 0.0, 0.0),
            is_calibrated=True,
        )
    )
    drr_cfg = DRRConfig(voxel_spacing_mm=(3.5, 3.5, 3.5), ray_step_mm=3.5)
    renderer = DRRRenderer(drr_cfg)
    ap_target = renderer.render_meshes([gt_mesh], ap_geom).image
    lat_target = renderer.render_meshes([gt_mesh], lat_geom).image

    opt_cfg = OptimizationConfig(
        phase1_max_iter=6,
        phase1_n_modes=1,
        phase1_drr_size=(40, 40),
        phase1_voxel_spacing_mm=(4.5, 4.5, 4.5),
        phase2_max_iter=8,
        phase2_n_modes=2,
        phase2_drr_size=(48, 48),
        phase2_voxel_spacing_mm=(4.0, 4.0, 4.0),
    )
    rec = KneeReconstructor(
        femur_ssm=ssm,
        drr_config=drr_cfg,
        img_config=ImageProcessingConfig(target_size=(48, 48)),
        opt_config=opt_cfg,
    )
    res = rec.reconstruct(
        ap_image=ap_target,
        ap_geometry=ap_geom,
        lateral_image=lat_target,
        lateral_geometry=lat_geom,
    )
    assert res.is_underconstrained is False
    assert res.phase1_result.final_loss <= res.phase1_result.initial_loss
    assert len(res.history) >= 2
    assert "femur" in res.reconstructed_meshes

    # AP-only mode must flag underconstrained
    ap_only = rec.reconstruct(ap_image=ap_target, ap_geometry=ap_geom)
    assert ap_only.is_underconstrained is True


def test_roi_box_preserved_during_reconstruction() -> None:
    from src.image_processing import preprocess_xray

    ssm = _build_small_femur_ssm()
    rec = KneeReconstructor(
        femur_ssm=ssm,
        opt_config=OptimizationConfig(
            phase1_max_iter=1,
            phase1_n_modes=1,
            phase1_drr_size=(32, 32),
            phase2_max_iter=1,
            phase2_n_modes=1,
            phase2_drr_size=(32, 32),
        ),
    )
    img = np.zeros((100, 100), dtype=np.float32)
    img[20:80, 30:70] = 200.0
    roi = (15, 25, 85, 75)
    proc = preprocess_xray(img, config=ImageProcessingConfig(target_size=(48, 48)), roi_box=roi)
    ap_geom = ProjectionGeometry(
        ProjectionViewConfig(view_name="AP", image_width=48, image_height=48, pixel_spacing_mm=(4.0, 4.0))
    )
    res = rec.reconstruct(ap_image=proc, ap_geometry=ap_geom)
    assert res.target_features["AP"].roi_box == roi
