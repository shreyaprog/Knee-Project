"""Fast synthetic end-to-end smoke test covering data -> SSM -> DRR -> 2D-3D recon -> eval."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DRRConfig, ImageProcessingConfig, OptimizationConfig, ProjectionViewConfig
from src.drr import DRRRenderer, ProjectionGeometry
from src.evaluation import (
    compute_2d_projection_metrics,
    compute_3d_surface_metrics,
    compute_geometric_measurements,
    save_evaluation_report,
)
from src.mesh_utils import save_mesh, transform_mesh
from src.reconstruction import BonePose, KneeReconstructor
from src.ssm import StatisticalShapeModel
from src.synthetic_anatomy import (
    FemurShapeParams,
    TibiaShapeParams,
    create_procedural_femur,
    create_procedural_tibia,
)


def test_end_to_end_dual_bone_synthetic_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)

    # 1. Generate small training sets of femur & tibia variations
    femur_train = [
        create_procedural_femur(
            FemurShapeParams(
                length_mm=125.0 + 5.0 * i,
                condyle_width_mm=34.0 + 1.8 * i,
                condyle_depth_mm=25.0 + 1.0 * i,
            ),
            n_rings=14,
            n_theta=14,
        )
        for i in range(5)
    ]
    tibia_train = [
        create_procedural_tibia(
            TibiaShapeParams(
                length_mm=125.0 + 5.0 * i,
                plateau_width_mm=33.0 + 1.6 * i,
                plateau_depth_mm=23.0 + 1.0 * i,
            ),
            n_rings=14,
            n_theta=14,
        )
        for i in range(5)
    ]

    # 2. Train separate SSMs
    femur_ssm, _ = StatisticalShapeModel.fit_from_meshes(
        "femur", femur_train, correspondence_method="icp_rbf", variance_threshold=0.95, seed=11
    )
    tibia_ssm, _ = StatisticalShapeModel.fit_from_meshes(
        "tibia", tibia_train, correspondence_method="icp_rbf", variance_threshold=0.95, seed=12
    )

    f_ssm_path = tmp_path / "femur_ssm.npz"
    t_ssm_path = tmp_path / "tibia_ssm.npz"
    femur_ssm.save(f_ssm_path)
    tibia_ssm.save(t_ssm_path)
    femur_ssm = StatisticalShapeModel.load(f_ssm_path, expected_bone="femur")
    tibia_ssm = StatisticalShapeModel.load(t_ssm_path, expected_bone="tibia")

    # 3. Synthesize a held-out ground-truth test knee with known pose perturbation
    fc = femur_ssm.mean_anatomical_centroid
    tc = tibia_ssm.mean_anatomical_centroid
    gt_femur = transform_mesh(
        femur_ssm.synthesize_mesh([0.5 * np.sqrt(femur_ssm.eigenvalues[0])]),
        translation_mm=(float(fc[0]) + 8.0, float(fc[1]) - 4.0, float(fc[2]) + 5.0),
        rotation_deg=(0.0, 6.0, 5.0),
    )
    gt_tibia = transform_mesh(
        tibia_ssm.synthesize_mesh([-0.4 * np.sqrt(tibia_ssm.eigenvalues[0])]),
        translation_mm=(float(tc[0]) - 6.0, float(tc[1]) + 4.0, float(tc[2]) - 5.0),
        rotation_deg=(4.0, -5.0, 0.0),
    )

    ap_geom = ProjectionGeometry(
        ProjectionViewConfig(
            view_name="AP",
            image_width=64,
            image_height=64,
            pixel_spacing_mm=(6.2, 6.2),
            beam_direction=(0.0, -1.0, 0.0),
            is_calibrated=True,
        )
    )
    lat_geom = ProjectionGeometry(
        ProjectionViewConfig(
            view_name="Lateral",
            image_width=64,
            image_height=64,
            pixel_spacing_mm=(6.2, 6.2),
            beam_direction=(-1.0, 0.0, 0.0),
            is_calibrated=True,
        )
    )

    drr_cfg = DRRConfig(voxel_spacing_mm=(4.0, 4.0, 4.0), ray_step_mm=3.5)
    renderer = DRRRenderer(drr_cfg)
    ap_proj = renderer.render_meshes([gt_femur, gt_tibia], ap_geom).image
    lat_proj = renderer.render_meshes([gt_femur, gt_tibia], lat_geom).image

    # 4. Run two-phase reconstruction starting from zero pose (perturbed relative to GT)
    opt_cfg = OptimizationConfig(
        phase1_max_iter=5,
        phase1_n_modes=1,
        phase1_drr_size=(36, 36),
        phase1_voxel_spacing_mm=(5.0, 5.0, 5.0),
        phase2_max_iter=6,
        phase2_n_modes=2,
        phase2_drr_size=(48, 48),
        phase2_voxel_spacing_mm=(4.2, 4.2, 4.2),
    )
    reconstructor = KneeReconstructor(
        femur_ssm=femur_ssm,
        tibia_ssm=tibia_ssm,
        drr_config=drr_cfg,
        img_config=ImageProcessingConfig(target_size=(48, 48)),
        opt_config=opt_cfg,
    )
    recon = reconstructor.reconstruct(
        ap_image=ap_proj,
        ap_geometry=ap_geom,
        lateral_image=lat_proj,
        lateral_geometry=lat_geom,
    )

    # Verify optimization improved over initial perturbed state
    assert recon.phase1_result.final_loss < recon.phase1_result.initial_loss

    # 5. Quantitative 3D & 2D evaluation + save artifacts
    surf_f = compute_3d_surface_metrics(recon.reconstructed_meshes["femur"], gt_femur, "femur", num_samples=500, units="mm")
    surf_t = compute_3d_surface_metrics(recon.reconstructed_meshes["tibia"], gt_tibia, "tibia", num_samples=500, units="mm")
    geom_f = compute_geometric_measurements(recon.reconstructed_meshes["femur"], "femur", units="mm")
    geom_t = compute_geometric_measurements(recon.reconstructed_meshes["tibia"], "tibia", units="mm")
    p2d_ap = compute_2d_projection_metrics(recon.target_features["AP"], recon.reconstructed_drrs["AP"].image, "AP")
    p2d_lat = compute_2d_projection_metrics(recon.target_features["Lateral"], recon.reconstructed_drrs["Lateral"].image, "Lateral")

    out_dir = tmp_path / "e2e_out"
    save_mesh(recon.reconstructed_meshes["femur"], out_dir / "femur_reconstructed.stl")
    save_mesh(recon.reconstructed_meshes["tibia"], out_dir / "tibia_reconstructed.stl")
    recon.save_history(out_dir)
    json_p, csv_p = save_evaluation_report(
        output_dir=out_dir,
        workflow_type="synthetic_3d_validated",
        projection_metrics=[p2d_ap, p2d_lat],
        geometric_metrics=[geom_f, geom_t],
        surface_metrics=[surf_f, surf_t],
    )

    assert json_p.exists() and csv_p.exists()
    assert np.isfinite(surf_f.rmse) and surf_f.rmse < 25.0
    assert np.isfinite(surf_t.rmse) and surf_t.rmse < 25.0


def test_point_to_mesh_and_real_workflow_report(tmp_path: Path) -> None:
    import json
    import trimesh
    from src.evaluation import compute_point_to_mesh_distances
    from src.image_processing import preprocess_xray

    box = trimesh.creation.box(extents=(10.0, 10.0, 10.0))  # spans [-5, 5]^3
    query = np.array([[0.0, 0.0, 8.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    dists = compute_point_to_mesh_distances(query, box)
    assert np.isclose(dists[0], 3.0, atol=1e-5)
    assert np.isclose(dists[1], 5.0, atol=1e-5)

    # Workflow B (real X-ray without 3D GT) must NOT fabricate 3D surface errors
    synth_xray = np.zeros((64, 64), dtype=np.float32)
    synth_xray[12:52, 24:40] = 180.0
    proc = preprocess_xray(synth_xray, config=ImageProcessingConfig(target_size=(64, 64)))
    p2d = compute_2d_projection_metrics(proc, synth_xray / 255.0, "AP")
    geom = compute_geometric_measurements(box, "femur", units="native_units")
    j_path, _ = save_evaluation_report(
        output_dir=tmp_path / "real_eval",
        workflow_type="real_xray_image_space_only",
        projection_metrics=[p2d],
        geometric_metrics=[geom],
        surface_metrics=None,
    )
    payload = json.loads(j_path.read_text(encoding="utf-8"))
    assert payload["has_3d_ground_truth"] is False
    assert payload["surface_3d_errors"] is None
