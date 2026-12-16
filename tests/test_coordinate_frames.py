"""Explicit model-to-projection frame mapping checks."""

import numpy as np
import pytest
import trimesh

from src.config import ProjectionViewConfig
from src.coordinate_frames import ModelToProjectionTransform
from src.drr import ProjectionGeometry


def test_shared_model_frame_transform_maps_coordinates_and_projection():
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mapping = ModelToProjectionTransform(
        scale_to_mm=2.0,
        rotation=rotation,
        translation_mm=(4.0, 5.0, 6.0),
        source_units="native",
        units_verified=True,
        axes_verified=True,
        verification_evidence="test calibration record",
    )
    points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mapped = mapping.transform_points(points)
    assert np.allclose(mapped, [[4.0, 7.0, 6.0], [2.0, 5.0, 6.0]])
    assert mapping.verified_for_physical_projection

    mesh = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
    transformed = mapping.transform_mesh(mesh)
    assert np.allclose(np.ptp(transformed.vertices, axis=0), [4.0, 2.0, 6.0])
    assert np.array_equal(transformed.faces, mesh.faces)

    geom = ProjectionGeometry(ProjectionViewConfig(image_width=64, image_height=64))
    projected_from_api = geom.project_points(mapped)
    projected_from_formula = geom.project_points(mapping.transform_points(points))
    assert np.allclose(projected_from_api, projected_from_formula)


def test_model_frame_mapping_requires_proper_rotation_and_evidence():
    with pytest.raises(ValueError, match="right-handed"):
        ModelToProjectionTransform(scale_to_mm=1, rotation=np.diag([-1.0, 1.0, 1.0]))

    unverified = ModelToProjectionTransform(
        scale_to_mm=1,
        rotation=np.eye(3),
        units_verified=True,
        axes_verified=True,
    )
    assert not unverified.verified_for_physical_projection


def test_shared_transform_maps_paired_centroid_offset_without_translation():
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mapping = ModelToProjectionTransform(
        scale_to_mm=2.0,
        rotation=rotation,
        translation_mm=(40.0, -12.0, 7.0),
        source_units="native",
    )
    femur = np.array([3.0, 8.0, -2.0])
    tibia = np.array([-1.0, 5.0, 4.0])
    mapped_delta = mapping.transform_points(femur[None, :])[0] - mapping.transform_points(tibia[None, :])[0]
    np.testing.assert_allclose(mapped_delta, mapping.transform_offset(femur - tibia))


