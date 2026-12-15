"""Tests that experimental fitting is image-conditioned rather than mean-only."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import ImageProcessingConfig
from src.experimental_fitting import (
    ArbitraryUnitProjector,
    _resolve_depth_intersection,
    fit_single_view,
)
from src.image_processing import preprocess_xray
from src.ssm import StatisticalShapeModel


def _models() -> dict[str, StatisticalShapeModel]:
    root = Path(__file__).resolve().parents[1] / "data" / "models"
    return {bone: StatisticalShapeModel.load(root / f"{bone}_ssm.npz", expected_bone=bone) for bone in ("femur", "tibia")}


def _processed(shift: int):
    image = np.zeros((128, 128), dtype=np.float32)
    image[20 + shift : 96 + shift, 28 + shift : 92 + shift] = 1.0
    return preprocess_xray(image, ImageProcessingConfig(target_size=(64, 64)))


def test_projector_converts_standardized_coefficients_to_native_scale() -> None:
    model = _models()["femur"]
    projector = ArbitraryUnitProjector(model, (64, 64), 1.0)
    standardized = np.ones(min(3, model.num_modes), dtype=np.float64)
    native = standardized * np.sqrt(np.maximum(model.eigenvalues[: len(standardized)], 1e-12))
    np.testing.assert_allclose(
        projector._native_vertices(standardized),
        model.synthesize_vertices(native, clamp=True),
    )


def test_intersecting_meshes_are_separated_along_estimated_depth() -> None:
    import trimesh

    meshes = {
        "femur": trimesh.creation.box(extents=(2.0, 2.0, 2.0)),
        "tibia": trimesh.creation.box(extents=(2.0, 2.0, 2.0)),
    }
    result = _resolve_depth_intersection(meshes)
    assert result["status"] == "clear_after_estimated_depth_shift"
    assert result["collision_before"] is True
    assert result["collision_after"] is False
    assert 1.99 < abs(result["depth_offset_native_units"]) <= 2.01


def test_image_changes_influence_pose_and_objective() -> None:
    models = _models()
    first = fit_single_view(_processed(0), models, max_iter=5)
    second = fit_single_view(_processed(12), models, max_iter=5)
    assert first.final_objective <= first.initial_objective
    assert second.final_objective <= second.initial_objective
    assert first.parameters != second.parameters
    assert any(np.linalg.norm(mesh.vertices - models[name].get_mean_vertices()) > 1e-3 for name, mesh in first.meshes.items())


def test_fitting_reports_missing_features() -> None:
    models = _models()
    blank = preprocess_xray(np.zeros((128, 128), dtype=np.float32), ImageProcessingConfig(target_size=(64, 64)))
    try:
        fit_single_view(blank, models, max_iter=2)
    except ValueError as exc:
        assert "no usable" in str(exc).lower()
    else:
        raise AssertionError("Blank image should not produce a successful fit")
