"""Unit tests for Shape Correspondence, GPA, PCA-based SSM, and NPZ persistence."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mesh_utils import transform_mesh
from src.ssm import (
    StatisticalShapeModel,
    establish_correspondence,
    generalized_procrustes_analysis,
)
from src.synthetic_anatomy import FemurShapeParams, create_procedural_femur


def _make_toy_ellipsoid_family(n_samples: int = 8) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Create analytically controlled ellipsoids with two known orthogonal deformation modes."""
    base = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
    rng = np.random.default_rng(7)
    meshes = []
    true_factors = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    for i in range(n_samples):
        sx = 1.0 + 0.35 * true_factors[i, 0]
        sz = 1.0 + 0.25 * true_factors[i, 1]
        verts = base.vertices.copy()
        verts[:, 0] *= sx
        verts[:, 2] *= sz
        m = trimesh.Trimesh(vertices=verts, faces=base.faces.copy(), process=False)
        # Apply arbitrary rigid pose so GPA must remove rotation/translation
        m = transform_mesh(
            m,
            translation_mm=rng.uniform(-20.0, 20.0, size=3),
            rotation_deg=rng.uniform(-25.0, 25.0, size=3),
        )
        meshes.append(m)
    return meshes, true_factors


def test_gpa_and_pca_on_toy_ellipsoids() -> None:
    meshes, _ = _make_toy_ellipsoid_family(n_samples=10)
    shapes = np.stack([m.vertices for m in meshes], axis=0)

    gpa = generalized_procrustes_analysis(shapes, normalize_scale=False, max_iter=40, tol=1e-6)
    assert gpa.converged
    assert np.allclose(gpa.mean_shape.mean(axis=0), 0.0, atol=1e-6)

    ssm, _ = StatisticalShapeModel.fit_from_corresponded_shapes(
        bone_name="femur",
        corresponded_shapes=shapes,
        reference_mesh=meshes[0],
        gpa_normalize_scale=False,
    )
    # 2 independent stretch axes should capture >98% of variance in first 2 modes
    assert ssm.cumulative_variance_ratio[1] > 0.98
    assert np.isclose(np.sum(ssm.explained_variance_ratio), 1.0, atol=1e-6)

    # Coefficient clamping check
    bounds = ssm.get_coefficient_bounds(sigma_bound=3.0)
    huge_b = np.array([1e6, -1e6])
    clamped = ssm.clamp_coefficients(huge_b, sigma_bound=3.0)
    assert np.isclose(clamped[0], bounds[0][1])
    assert np.isclose(clamped[1], bounds[1][0])

    # Shape synthesis & projection round-trip
    test_b = np.array([0.5 * bounds[0][1], -0.4 * bounds[1][1]])
    synth_verts = ssm.synthesize_vertices(test_b, clamp=True)
    proj_b, _ = ssm.project(synth_verts, n_modes=2, align_rigidly=False)
    assert np.allclose(proj_b, test_b, atol=1e-5)


def test_gpa_scale_normalization_removes_isotropic_scale() -> None:
    base = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
    shapes = np.stack([base.vertices * s for s in (0.5, 1.0, 1.5, 2.0)], axis=0)
    gpa = generalized_procrustes_analysis(shapes, normalize_scale=True, max_iter=30, tol=1e-7)
    # All shapes become identical after scale normalization
    diffs = np.max(np.linalg.norm(gpa.aligned_shapes - gpa.mean_shape[None, ...], axis=2))
    assert diffs < 1e-5


def test_correspondence_and_serialization_roundtrip(tmp_path: Path) -> None:
    # Build two procedural femurs with DIFFERENT subdivisions (different vertex counts!)
    f1 = create_procedural_femur(FemurShapeParams(length_mm=125.0, condyle_width_mm=34.0), n_rings=16, n_theta=18)
    f2 = create_procedural_femur(FemurShapeParams(length_mm=142.0, condyle_width_mm=40.0), n_rings=20, n_theta=22)
    f3 = create_procedural_femur(FemurShapeParams(length_mm=132.0, condyle_width_mm=37.0), n_rings=18, n_theta=20)

    ref_mesh, corr = establish_correspondence([f1, f2, f3], method="icp_rbf", max_acceptable_mean_error_mm=5.0)
    assert len(corr) == 3
    n_ref = len(ref_mesh.vertices)
    assert all(r.registered_vertices.shape == (n_ref, 3) for r in corr)
    assert all(r.mean_surface_error_mm < 3.5 for r in corr)

    ssm, diag = StatisticalShapeModel.fit_from_meshes(
        bone_name="femur",
        meshes=[f1, f2, f3],
        correspondence_method="icp_rbf",
        variance_threshold=0.99,
    )
    assert ssm.num_modes >= 1
    assert diag["gpa_converged"] is True

    out_path = tmp_path / "femur_ssm.npz"
    ssm.save(out_path)
    loaded = StatisticalShapeModel.load(out_path, expected_bone="femur")
    assert loaded.bone_name == "femur"
    assert np.allclose(loaded.mean_shape, ssm.mean_shape)
    assert np.allclose(loaded.components, ssm.components)
    assert np.allclose(loaded.eigenvalues, ssm.eigenvalues)

    # Mismatched bone expectation must raise ValueError
    try:
        StatisticalShapeModel.load(out_path, expected_bone="tibia")
    except ValueError:
        return
    raise AssertionError("Expected ValueError on bone mismatch.")
