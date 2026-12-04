"""Unit tests for 3D mesh loading, cleaning, transforms, ICP, and voxelization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mesh_utils import (
    build_rigid_transform,
    center_mesh,
    clean_mesh,
    compute_rigid_alignment_kabsch,
    icp_align,
    load_mesh,
    save_mesh,
    scale_mesh,
    transform_mesh,
    validate_mesh,
    voxelize_mesh,
)
from src.synthetic_anatomy import create_procedural_femur, create_procedural_tibia


def test_mesh_save_reload_clean_and_validate(tmp_path: Path) -> None:
    femur = create_procedural_femur(n_rings=20, n_theta=20)
    report = validate_mesh(femur)
    assert report.is_valid
    assert report.is_watertight
    assert report.surface_area > 0.0
    assert report.volume is not None and report.volume > 0.0

    for ext in (".stl", ".ply", ".obj"):
        out_path = tmp_path / f"femur{ext}"
        save_mesh(femur, out_path)
        reloaded = load_mesh(out_path, clean=True)
        assert len(reloaded.vertices) > 0
        assert len(reloaded.faces) > 0
        assert np.allclose(reloaded.bounds, femur.bounds, atol=1e-2)


def test_mesh_clean_removes_duplicate_vertices() -> None:
    box = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    # Unmerge vertices to create duplicates
    unmerged = trimesh.Trimesh(
        vertices=box.vertices[box.faces].reshape(-1, 3),
        faces=np.arange(len(box.faces) * 3).reshape(-1, 3),
        process=False,
    )
    assert len(unmerged.vertices) > len(box.vertices)
    cleaned = clean_mesh(unmerged)
    assert len(cleaned.vertices) == len(box.vertices)


def test_transforms_and_icp_alignment() -> None:
    tibia = create_procedural_tibia(n_rings=20, n_theta=20)
    centered, _ = center_mesh(tibia, method="centroid")
    assert np.allclose(centered.vertices.mean(axis=0), 0.0, atol=1e-6)

    scaled = scale_mesh(centered, 1.5)
    assert np.allclose(scaled.extents, centered.extents * 1.5, atol=1e-5)

    moved = transform_mesh(
        centered,
        translation_mm=(12.0, -7.5, 5.0),
        rotation_deg=(8.0, -10.0, 12.0),
    )

    # Known correspondence Kabsch recovery
    mat, scale = compute_rigid_alignment_kabsch(centered.vertices, moved.vertices, allow_scaling=False)
    recovered = (centered.vertices @ mat[:3, :3].T) + mat[:3, 3]
    assert np.allclose(scale, 1.0, atol=1e-6)
    assert np.allclose(recovered, moved.vertices, atol=1e-6)

    # Geometric ICP alignment from perturbed pose
    aligned_pts, _, icp_info = icp_align(
        centered.vertices, moved.vertices, max_iterations=40, tolerance=1e-5
    )
    assert icp_info["final_mean_distance"] < 1.5

    # Build rigid transform check
    rt = build_rigid_transform((1.0, 2.0, 3.0), (0.0, 0.0, 90.0))
    assert rt.shape == (4, 4)
    assert np.allclose(rt[:3, 3], [1.0, 2.0, 3.0])


def test_voxelize_mesh_produces_valid_volume() -> None:
    femur = create_procedural_femur(n_rings=24, n_theta=24)
    vol = voxelize_mesh(femur, spacing_mm=(3.0, 3.0, 3.0), bone_attenuation=0.03)
    stats = vol.validate()
    assert stats["is_finite"] is True
    assert stats["nonzero_voxels"] > 50
    assert np.isclose(stats["max_value"], 0.03, atol=1e-6)
    assert np.isclose(stats["min_value"], 0.0, atol=1e-6)
