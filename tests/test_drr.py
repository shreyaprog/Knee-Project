"""Unit tests for projection geometry and CPU ray-casting DRR generation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DRRConfig, ProjectionViewConfig
from src.drr import DRRRenderer, ProjectionGeometry
from src.mesh_utils import transform_mesh, voxelize_mesh
from src.synthetic_anatomy import FemurShapeParams, create_procedural_femur


def test_drr_dimensions_and_reproducibility() -> None:
    femur = create_procedural_femur(FemurShapeParams(), n_rings=20, n_theta=20)
    ap_cfg = ProjectionViewConfig(
        view_name="AP",
        image_width=64,
        image_height=64,
        pixel_spacing_mm=(2.5, 2.5),
        beam_direction=(0.0, -1.0, 0.0),
    )
    geom = ProjectionGeometry(ap_cfg)
    renderer = DRRRenderer(DRRConfig(voxel_spacing_mm=(3.0, 3.0, 3.0), ray_step_mm=2.5))

    drr1 = renderer.render_meshes([femur], geom)
    drr2 = renderer.render_meshes([femur], geom)

    assert drr1.image.shape == (64, 64)
    assert np.allclose(drr1.image, drr2.image)
    assert np.all(np.isfinite(drr1.image))
    assert float(drr1.line_integral.max()) > 0.0
    assert float(drr1.transmitted_intensity.min()) < 1.0


def test_drr_ap_vs_lateral_and_pose_effects() -> None:
    femur = create_procedural_femur(FemurShapeParams(condyle_width_mm=42.0, condyle_depth_mm=22.0), n_rings=20, n_theta=20)
    vol = voxelize_mesh(femur, spacing_mm=(3.0, 3.0, 3.0), bone_attenuation=0.03)
    renderer = DRRRenderer(DRRConfig(ray_step_mm=2.5))

    ap_geom = ProjectionGeometry(
        ProjectionViewConfig(
            view_name="AP",
            image_width=64,
            image_height=64,
            pixel_spacing_mm=(3.0, 3.0),
            beam_direction=(0.0, -1.0, 0.0),
        )
    )
    lat_geom = ProjectionGeometry(
        ProjectionViewConfig(
            view_name="Lateral",
            image_width=64,
            image_height=64,
            pixel_spacing_mm=(3.0, 3.0),
            beam_direction=(-1.0, 0.0, 0.0),
        )
    )

    ap_drr = renderer.render_volume(vol, ap_geom)
    lat_drr = renderer.render_volume(vol, lat_geom)
    # AP and Lateral projections of an asymmetric femur must differ significantly
    assert np.mean(np.abs(ap_drr.image - lat_drr.image)) > 0.02

    # Translation shifts projection center-of-mass
    shifted_femur = transform_mesh(femur, translation_mm=(20.0, 0.0, 15.0))
    shifted_drr = renderer.render_meshes([shifted_femur], ap_geom)
    assert np.mean(np.abs(ap_drr.image - shifted_drr.image)) > 0.02

    # Rotation alters projection appearance
    rot_femur = transform_mesh(femur, rotation_deg=(0.0, 0.0, 35.0))
    rot_drr = renderer.render_meshes([rot_femur], ap_geom)
    assert np.mean(np.abs(ap_drr.image - rot_drr.image)) > 0.01


def test_parallel_and_arbitrary_angle_projection() -> None:
    femur = create_procedural_femur(n_rings=18, n_theta=18)
    geom = ProjectionGeometry.from_azimuth_elevation(
        view_name="Oblique45",
        azimuth_deg=45.0,
        elevation_deg=10.0,
        image_size=(48, 48),
        pixel_spacing_mm=(3.5, 3.5),
        projection_type="parallel",
    )
    renderer = DRRRenderer(DRRConfig(voxel_spacing_mm=(3.5, 3.5, 3.5), ray_step_mm=3.0))
    res = renderer.render_meshes([femur], geom)
    assert res.image.shape == (48, 48)
    assert float(res.image.max()) > 0.5
