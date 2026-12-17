"""Promote validated coordinate-PCA candidates while retaining mesh-quality caveats.

This script reuses the full 102-subject fits already stored in the provisional
SSM files. It does not refit or alter any raw/processed/provisional geometry.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ssm import StatisticalShapeModel

PROVISIONAL = ROOT / "outputs/reports/anatomical_ssm/provisional_models"
PROCESSED = ROOT / "data/processed/anatomical_variation"
REPORT = ROOT / "outputs/reports/anatomical_ssm"
MODELS = ROOT / "data/models"
VARIANCE_THRESHOLD = 0.95


def rms_vertex_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def finalize_bone(bone: str) -> dict:
    candidate_path = PROVISIONAL / f"{bone}_ssm_candidate.npz"
    output_path = MODELS / f"{bone}_ssm.npz"
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite model: {output_path}")
    print(f"{bone}: loading cached coordinate-PCA candidate...", flush=True)
    model = StatisticalShapeModel.load(candidate_path, expected_bone=bone)
    dataset_path = PROCESSED / f"{bone}_registered_shapes.npz"
    print(f"{bone}: loading processed source coordinates...", flush=True)
    with np.load(dataset_path, allow_pickle=False) as ds:
        subject_ids = [str(x) for x in ds["subject_ids"]]
        all_node_ids = ds["node_ids"].astype(np.int64, copy=True)
        all_coords = ds["coordinates_all_nodes"].astype(np.float64, copy=False)
        surface_idx = ds["surface_node_indices"].astype(np.int64, copy=True)
        surface_node_ids = ds["surface_node_ids"].astype(np.int64, copy=True)
        element_ids = ds["element_ids"].astype(np.int64, copy=True)
        element_node_ids = ds["element_node_ids"].astype(np.int64, copy=True)
        faces = ds["faces"].astype(np.int64, copy=True)
        unused_node_ids = ds["unused_node_ids"].astype(np.int64, copy=True)
        unused_coords = ds["unused_node_coordinates"].astype(np.float64, copy=False)
    shapes = all_coords[:, surface_idx, :]
    if len(subject_ids) != 102 or shapes.shape[1:] != (model.num_vertices, 3):
        raise ValueError(f"{bone}: subject/vertex dimensions do not match the SSM")
    if not np.array_equal(faces, model.reference_faces):
        raise ValueError(f"{bone}: model reference faces differ from processed source topology")
    if not np.array_equal(surface_node_ids, all_node_ids[surface_idx]):
        raise ValueError(f"{bone}: surface node-ID ordering mismatch")
    if not np.array_equal(model.reference_vertices, shapes[0]):
        raise ValueError(f"{bone}: reference vertices do not match first subject surface coordinates")
    numeric_arrays = (model.mean_shape, model.components, model.eigenvalues,
                      model.explained_variance_ratio, model.reference_vertices)
    if not all(np.isfinite(x).all() for x in numeric_arrays):
        raise ValueError(f"{bone}: non-finite PCA/model values")
    if np.any(model.eigenvalues <= 0) or np.any(np.diff(model.eigenvalues) > 1e-10):
        raise ValueError(f"{bone}: eigenvalues must be positive and descending")
    if model.components.shape != (3 * model.num_vertices, model.num_modes):
        raise ValueError(f"{bone}: PCA component dimensions are invalid")
    total_var = float(model.training_metadata["total_variance"])
    expected_ratio = model.eigenvalues / total_var
    if not np.allclose(model.explained_variance_ratio, expected_ratio, rtol=1e-8, atol=1e-12):
        raise ValueError(f"{bone}: explained variance ratios do not match eigenvalues/total variance")
    variance_retained = float(model.cumulative_variance_ratio[-1])
    if variance_retained < VARIANCE_THRESHOLD:
        raise ValueError(f"{bone}: retained PCA modes explain less than 95% variance")
    orthogonality_error = float(np.max(np.abs(model.components.T @ model.components - np.eye(model.num_modes))))
    if orthogonality_error > 1e-8:
        raise ValueError(f"{bone}: PCA components are not orthonormal ({orthogonality_error})")

    # Reproject all 102 registered coordinate shapes with the existing SSM API.
    errors = []
    print(f"{bone}: validating reconstructions for {len(shapes)} subjects...", flush=True)
    for index, shape in enumerate(shapes, start=1):
        _, reconstructed = model.project(shape, n_modes=model.num_modes, align_rigidly=True)
        if not np.isfinite(reconstructed).all():
            raise ValueError(f"{bone}: non-finite training reconstruction")
        errors.append(rms_vertex_error(shape, reconstructed))
        if index % 10 == 0 or index == len(shapes):
            print(f"{bone}: validated {index}/{len(shapes)} reconstructions", flush=True)
    errors = np.asarray(errors, dtype=np.float64)

    mean_mesh = model.get_mean_mesh()
    mean_tri = mean_mesh.vertices[mean_mesh.faces]
    mean_area = np.linalg.norm(np.cross(mean_tri[:, 1]-mean_tri[:, 0], mean_tri[:, 2]-mean_tri[:, 0]), axis=1) * 0.5
    geom_report = json.loads((REPORT / "degenerate_geometry_analysis.json").read_text(encoding="utf-8"))[bone]
    correction_report = json.loads((REPORT / "correction_simulations.json").read_text(encoding="utf-8"))[bone]
    g = geom_report
    training_metadata = dict(model.training_metadata)
    training_metadata.update({
        "num_training_shapes": 102,
        "num_vertices": model.num_vertices,
        "num_modes_fit": 101,
        "num_modes_retained": model.num_modes,
        "variance_threshold": VARIANCE_THRESHOLD,
        "variance_retained": variance_retained,
        "mode_selection_rule": "smallest number of leading modes reaching at least 95% cumulative variance",
        "training_reconstruction_rmse_native_units": errors.tolist(),
        "training_reconstruction_rmse_mean_native_units": float(errors.mean()),
        "training_reconstruction_rmse_max_native_units": float(errors.max()),
        "coordinate_dataset": str(dataset_path.relative_to(ROOT)).replace("\\", "/"),
        "coordinate_units": "unknown; native DU register coordinates",
        "coordinate_axes": "unverified",
        "physical_projection_ready": False,
        "physical_projection_blocker": "DU registered coordinate units and axis convention are not verified against the application's millimetre anatomical frame",
        "surface_geometry_validation": {
            "exact_zero_area_triangle_count_min_median_max": g["exact_zero_triangle_count_min_median_max"],
            "exact_zero_area_triangle_fraction_all_facets": g["exact_zero_triangle_fraction_all_facets"],
            "duplicate_coordinate_group_count_min_median_max": g["exact_duplicate_group_count_min_median_max"],
            "exact_duplicate_group_signatures_common_to_all_subjects": g["groups_shared_by_all_102_subjects"],
            "element_ids_degenerate_in_all_subjects": g["element_ids_degenerate_in_all_102_subjects"],
            "stl_inp_facet_comparison_samples": correction_report["stl_inp_facet_comparison_samples"],
            "mean_mesh_exact_zero_area_faces": int(np.count_nonzero(mean_area == 0)),
            "mean_mesh_min_positive_area_native_units2": float(mean_area[mean_area > 0].min()),
            "interpretation": "PCA numerical validation is separate from per-subject surface validity; raw training coordinates/topology were not repaired."
        }
    })
    coordinate_system = {
        "name": "DU registered coordinate frame",
        "units": "unknown",
        "axes": "unverified",
        "units_verified": False,
        "axes_verified": False,
        "physical_projection_ready": False
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with np.load(candidate_path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files
                  if name not in {"training_metadata_json", "coordinate_system_json"}}
    arrays["training_metadata_json"] = np.asarray(json.dumps(training_metadata))
    arrays["coordinate_system_json"] = np.asarray(json.dumps(coordinate_system))
    # Preserve the exact topological identity alongside the loader-compatible
    # reference faces. Full subject coordinates remain in the external dataset.
    arrays["reference_node_ids"] = surface_node_ids
    arrays["reference_element_ids"] = element_ids
    arrays["reference_element_node_ids"] = element_node_ids
    arrays["all_source_node_ids"] = all_node_ids
    arrays["unused_node_ids"] = unused_node_ids
    arrays["unused_reference_coordinates"] = unused_coords[0]
    arrays["topology_metadata_json"] = np.asarray(json.dumps({
        "surface_node_order": "ascending original INP node ID",
        "reference_faces": "triangle rows indexed into reference_node_ids",
        "element_connectivity": "original INP element order and original node IDs",
        "all_subject_coordinates_path": str(dataset_path.relative_to(ROOT)).replace("\\", "/"),
        "unused_nodes_preserved_in_external_dataset": True
    }))
    print(f"{bone}: writing validated coordinate-only model to {output_path}...", flush=True)
    np.savez_compressed(output_path, **arrays)

    # Existing model loader must ignore provenance/topology extensions safely.
    loaded = StatisticalShapeModel.load(output_path, expected_bone=bone)
    if loaded.num_modes != model.num_modes or not np.array_equal(loaded.reference_faces, faces):
        raise ValueError(f"{bone}: final model failed loader/topology round-trip")
    print(f"{bone}: model validation passed; physical X-ray projection remains blocked.", flush=True)
    return {
        "bone": bone, "path": str(output_path.relative_to(ROOT)).replace("\\", "/"),
        "num_subjects": len(subject_ids), "num_vertices": loaded.num_vertices,
        "num_faces": len(loaded.reference_faces), "num_modes": loaded.num_modes,
        "explained_variance_retained": variance_retained,
        "eigenvalues_min_max": [float(loaded.eigenvalues.min()), float(loaded.eigenvalues.max())],
        "component_orthogonality_max_error": orthogonality_error,
        "training_rmse_native_units_mean_max": [float(errors.mean()), float(errors.max())],
        "mean_surface_exact_zero_faces": int(np.count_nonzero(mean_area == 0)),
        "coordinate_system": loaded.coordinate_system,
        "physical_projection_ready": False,
        "candidate_unchanged": True
    }


def main() -> None:
    print("Finalizing cached coordinate-only SSM candidates; source meshes will not be modified.", flush=True)
    results = {}
    for bone in ("femur", "tibia"):
        output_path = MODELS / f"{bone}_ssm.npz"
        if output_path.exists():
            model = StatisticalShapeModel.load(output_path, expected_bone=bone)
            print(f"{bone}: existing model is valid; leaving it unchanged.", flush=True)
            results[bone] = {
                "bone": bone,
                "path": str(output_path.relative_to(ROOT)).replace("\\", "/"),
                "num_vertices": model.num_vertices,
                "num_faces": len(model.reference_faces),
                "num_modes": model.num_modes,
                "explained_variance_retained": float(model.cumulative_variance_ratio[-1]),
                "coordinate_system": model.coordinate_system,
                "physical_projection_ready": model.has_verified_physical_frame,
                "reused_existing_model": True,
            }
        else:
            results[bone] = finalize_bone(bone)
    (REPORT / "final_model_validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Both coordinate-only models finalized. Physical X-ray reconstruction is not enabled.", flush=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
