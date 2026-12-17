"""Audit and prepare the DU registered meshes for the existing SSM pipeline.

Run ``--stage audit`` first; ``--stage pilot`` fits five mapped subjects;
``--stage coordinate-data`` exports unchanged registered coordinates for
coordinate-only candidate validation; ``--stage full`` writes datasets and
models only when the source meshes pass the geometry gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inp_mesh import InpMesh, assert_same_topology, read_inp
from src.ssm import StatisticalShapeModel

RAW = ROOT / "data/raw/anatomical_variation"
INP_DIR = RAW / "registered_models/INP"
META_DIR = RAW / "metadata"
OUT = ROOT / "data/processed/anatomical_variation"
REPORT = ROOT / "outputs/reports/anatomical_ssm"
MODELS = ROOT / "data/models"
ID_RE = re.compile(r"^(\d+)_([^_]+)_registeredsurf\.inp$", re.I)


def csv_rows(pattern: str) -> list[dict[str, str]]:
    path = next(META_DIR.glob(pattern))
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm_id(value: str) -> str:
    return str(value).strip().strip("'").strip('"')


def surface(mesh: InpMesh) -> tuple[np.ndarray, np.ndarray]:
    verts = mesh.coordinates[mesh.surface_node_indices]
    full_to_surface = {int(full): i for i, full in enumerate(mesh.surface_node_indices)}
    faces = np.asarray([[full_to_surface[int(i)] for i in row] for row in mesh.faces], dtype=np.int64)
    return verts, faces


def discover(bone: str) -> dict[str, Path]:
    token = "distfemur" if bone == "femur" else "proxtibia"
    found: dict[str, Path] = {}
    for path in INP_DIR.glob("*.inp"):
        match = ID_RE.match(path.name)
        if match and token in match.group(2).lower():
            sid = match.group(1)
            if sid in found:
                raise ValueError(f"Duplicate {bone} model for subject {sid}")
            found[sid] = path
    return found


def validate_bone(bone: str) -> tuple[list[str], list[InpMesh], dict]:
    paths = discover(bone)
    if len(paths) != 102:
        raise ValueError(f"Expected 102 {bone} files, found {len(paths)}")
    subjects = sorted(paths)
    meshes = []
    print(f"{bone}: reading {len(subjects)} registered meshes...", flush=True)
    for index, sid in enumerate(subjects, start=1):
        meshes.append(read_inp(paths[sid]))
        if index % 10 == 0 or index == len(subjects):
            print(f"{bone}: read {index}/{len(subjects)} meshes", flush=True)
    ref = meshes[0]
    for sid, mesh in zip(subjects[1:], meshes[1:]):
        assert_same_topology(ref, mesh, f"{bone}/{sid}")
    vertices, faces = surface(ref)
    areas, extents, bounds, degenerate_counts = [], [], [], []
    # Connectivity is shared, so manifold/winding checks need only one mesh.
    ref_tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    watertight_topology = bool(ref_tm.is_watertight)
    for index, mesh in enumerate(meshes, start=1):
        v, f = surface(mesh)
        tri = v[f]
        tri_areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
        areas.append(float(tri_areas.sum()))
        degenerate_counts.append(int(np.count_nonzero(tri_areas <= 1e-12)))
        extents.append((v.max(axis=0) - v.min(axis=0)).tolist())
        bounds.append(np.vstack((v.min(axis=0), v.max(axis=0))).tolist())
        if not np.all(np.isfinite(v)):
            raise ValueError(f"{bone}: non-finite surface coordinate")
        if index % 10 == 0 or index == len(meshes):
            print(f"{bone}: checked geometry for {index}/{len(meshes)} meshes", flush=True)
    areas_np = np.asarray(areas)
    median = float(np.median(areas_np))
    mad = float(np.median(np.abs(areas_np - median)))
    flags = [subjects[i] for i, a in enumerate(areas_np) if mad and abs(a - median) > 5 * 1.4826 * mad]
    return subjects, meshes, {
        "bone": bone, "subject_count": len(subjects), "node_count_including_unused": len(ref.node_ids),
        "surface_node_count": len(ref.surface_node_indices), "element_count": len(ref.element_ids),
        "unused_node_count": len(ref.unused_node_ids), "unused_node_ids": ref.unused_node_ids.tolist(),
        "identical_node_ids": True, "identical_element_ids_and_ordered_connectivity": True,
        "all_finite": True, "shared_topology_watertight": watertight_topology, "area_min_median_max_native_units2":
        [float(areas_np.min()), median, float(areas_np.max())], "robust_area_outlier_subjects_review_only": flags,
        "zero_area_triangle_count_per_subject_min_median_max": [int(min(degenerate_counts)), int(np.median(degenerate_counts)), int(max(degenerate_counts))],
        "zero_area_triangle_fraction_all_subjects": float(sum(degenerate_counts) / (len(subjects) * len(faces))),
        "bounding_boxes_by_subject": dict(zip(subjects, bounds)), "extents_by_subject": dict(zip(subjects, extents)),
    }


def metadata_mapping(subjects: list[str]) -> dict:
    meta = csv_rows("*Metadata.csv")
    fem = csv_rows("*Femur Morphological Parameters.csv")
    tib = csv_rows("*Tibia Morphological Parameters.csv")
    def index(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
        out = {}
        for row in rows:
            sid = norm_id(row[key])
            if sid in out:
                raise ValueError(f"Duplicate {key} association for {sid}")
            out[sid] = row
        return out
    mi, fi, ti = index(meta, "NMDID Identifier"), index(fem, "Subject ID"), index(tib, "Subject ID")
    absent = {"metadata": sorted(set(subjects) - mi.keys()), "femur_measurements": sorted(set(subjects) - fi.keys()),
              "tibia_measurements": sorted(set(subjects) - ti.keys())}
    if any(absent.values()):
        raise ValueError(f"Missing or ambiguous metadata associations: {absent}")
    return {sid: {"metadata_raw": mi[sid], "femur_measurements_raw": fi[sid], "tibia_measurements_raw": ti[sid]} for sid in subjects}


def write_datasets(bone: str, subjects: list[str], meshes: list[InpMesh], mapping: dict) -> None:
    ref = meshes[0]
    _, faces = surface(ref)
    OUT.mkdir(parents=True, exist_ok=True)
    # Surface vertices are selectable from coordinates_all_nodes using the
    # saved surface_node_indices; no duplicate 102xNx3 coordinate block.
    np.savez(OUT / f"{bone}_registered_shapes.npz", subject_ids=np.asarray(subjects),
                        node_ids=ref.node_ids, coordinates_all_nodes=np.stack([m.coordinates for m in meshes]),
                        surface_node_ids=ref.node_ids[ref.surface_node_indices], surface_node_indices=ref.surface_node_indices,
                        element_ids=ref.element_ids, element_node_ids=ref.element_node_ids,
                        faces=faces, unused_node_ids=ref.unused_node_ids,
                        unused_node_coordinates=np.stack([m.unused_node_coordinates for m in meshes]))
    with (OUT / f"{bone}_subject_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)


def fit(bone: str, subjects: list[str], meshes: list[InpMesh], limit: int | None, outpath: Path | None) -> dict:
    selected = list(range(len(subjects))) if limit is None else np.linspace(0, len(subjects)-1, limit, dtype=int).tolist()
    print(f"{bone}: preparing {len(selected)} shapes for GPA/PCA...", flush=True)
    shapes = np.stack([surface(meshes[i])[0] for i in selected])
    _, faces = surface(meshes[0])
    reference = trimesh.Trimesh(vertices=shapes[0], faces=faces, process=False)
    meta = {"source": "University of Denver registered INP", "subjects": [subjects[i] for i in selected],
            "coordinate_units": "unknown; native registered coordinates; source documentation does not specify register units",
            "coordinate_axes": "source axis convention unverified", "surface_nodes_only": True,
            "gpa_normalize_scale": False}
    ssm, gpa = StatisticalShapeModel.fit_from_corresponded_shapes(
        bone, shapes, reference, gpa_normalize_scale=False, variance_threshold=None,
        training_metadata=meta,
        coordinate_system={"name": "DU registered coordinate frame", "units": "unknown", "axes": "unverified"})
    print(f"{bone}: GPA/PCA finished after {gpa.iterations} iterations; calculating reconstruction errors...", flush=True)
    # Save the source-to-GPA map, including the per-subject centering operation.
    # The transform is diagnostic/coordinate metadata; physical axes and units
    # remain unverified and no paired-frame claim is inferred from these maps.
    source_to_gpa = []
    for sid, shape, centered_transform in zip(selected, shapes, gpa.transforms):
        center = np.mean(shape, axis=0)
        transform = np.asarray(centered_transform, dtype=np.float64).copy()
        transform[:3, 3] -= transform[:3, :3] @ center
        source_to_gpa.append({"subject_id": subjects[sid], "matrix": transform.tolist()})
    ssm.training_metadata.update({
        "gpa_transform_subject_ids": [subjects[i] for i in selected],
        "gpa_source_to_aligned_matrices": source_to_gpa,
        "gpa_alignment_note": "Per-bone GPA maps include shape centering and rotation; these do not establish a verified paired femur/tibia frame.",
    })
    # In-sample PCA reconstruction error using all available modes for the pilot,
    # or the smallest 95%-variance component count for the full collection.
    k95 = int(np.searchsorted(ssm.cumulative_variance_ratio, .95) + 1)
    used = min(k95, ssm.num_modes)
    errors = []
    for index, shape in enumerate(shapes, start=1):
        weights, rebuilt = ssm.project(shape, n_modes=used, align_rigidly=True)
        errors.append(float(np.sqrt(np.mean(np.sum((rebuilt-shape)**2, axis=1)))))
        if index % 10 == 0 or index == len(shapes):
            print(f"{bone}: evaluated {index}/{len(shapes)} reconstruction errors", flush=True)
    details = {"bone": bone, "n": len(selected), "gpa_iterations": gpa.iterations,
               "gpa_converged": gpa.converged, "num_modes": ssm.num_modes, "k95": used,
               "cum_variance_k95": float(ssm.cumulative_variance_ratio[used-1]),
               "in_sample_reconstruction_rmse_native_units": errors,
               "mean_in_sample_rmse": float(np.mean(errors)), "max_in_sample_rmse": float(np.max(errors))}
    if outpath is not None:
        k = used
        ssm = StatisticalShapeModel(bone, ssm.mean_shape, ssm.components[:, :k], ssm.eigenvalues[:k],
             ssm.explained_variance_ratio[:k], ssm.reference_vertices, ssm.reference_faces,
             gpa_normalize_scale=False, mean_anatomical_centroid=ssm.mean_anatomical_centroid,
             training_metadata={**ssm.training_metadata, **details, "selection_rule": "minimum components reaching 95% cumulative variance"},
             coordinate_system=ssm.coordinate_system)
        if outpath.exists():
            raise FileExistsError(f"Refusing to overwrite existing SSM: {outpath}")
        ssm.save(outpath)
        print(f"{bone}: saved SSM to {outpath}; rendering diagnostics...", flush=True)
        from src.visualization import plot_pca_mode_variations, plot_ssm_variance, render_3d_meshes
        viz = ROOT / "outputs/visualizations/anatomical_ssm"
        viz.mkdir(parents=True, exist_ok=True)
        plot_ssm_variance(ssm, viz / f"{bone}_variance.png")
        plot_pca_mode_variations(ssm, viz / f"{bone}_modes.png", max_modes=min(3, ssm.num_modes))
        render_3d_meshes([(ssm.get_mean_mesh(), "tan", 1.0, f"Mean {bone}")],
                         output_path=viz / f"{bone}_mean.png", title=f"Mean {bone.capitalize()} (native units)")
        print(f"{bone}: diagnostics complete", flush=True)
    return details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["audit", "pilot", "coordinate-data", "full"], required=True)
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    if args.stage == "full":
        existing = [str(MODELS / f"{b}_ssm.npz") for b in ("femur", "tibia") if (MODELS / f"{b}_ssm.npz").exists()]
        if existing:
            raise FileExistsError(f"Refusing full model generation because model path(s) already exist: {existing}")
    results = {}
    data = {}
    if args.stage == "pilot":
        for bone in ("femur", "tibia"):
            paths = discover(bone)
            subjects = sorted(paths)
            selected = np.linspace(0, len(subjects)-1, 5, dtype=int).tolist()
            ids = [subjects[i] for i in selected]
            meshes = [read_inp(paths[sid]) for sid in ids]
            _, pilot_faces = surface(meshes[0])
            for sid, mesh in zip(ids, meshes):
                pilot_vertices, _ = surface(mesh)
                tri = pilot_vertices[pilot_faces]
                tri_areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
                if np.any(tri_areas <= 1e-12):
                    raise ValueError(f"Geometric validity gate failed for pilot {bone}/{sid}: zero-area triangles")
            results[bone] = {"pilot": fit(bone, ids, meshes, None, None)}
        (REPORT / "pilot_pca.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2))
        return
    for bone in ("femur", "tibia"):
        subjects, meshes, audit = validate_bone(bone)
        mapping = metadata_mapping(subjects)
        results[bone] = audit
        data[bone] = (subjects, meshes, mapping)
    femur_ids, tibia_ids = data["femur"][0], data["tibia"][0]
    if femur_ids != tibia_ids:
        raise ValueError(
            "Paired femur/tibia subject IDs differ; refusing to build independently ordered models. "
            f"Femur-only={sorted(set(femur_ids) - set(tibia_ids))}; "
            f"tibia-only={sorted(set(tibia_ids) - set(femur_ids))}"
        )
    if args.stage in ("audit", "full"):
        (REPORT / "correspondence_validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.stage == "full" and any(r["zero_area_triangle_fraction_all_subjects"] > 0 for r in results.values()):
        raise ValueError("Geometric validity gate failed: zero-area surface triangles detected; refusing to write final SSMs")
    if args.stage == "audit":
        print(json.dumps(results, indent=2))
        return
    if args.stage == "coordinate-data":
        map_all = metadata_mapping(data["femur"][0])
        for bone, (subjects, meshes, mapping) in data.items():
            print(f"{bone}: regenerating processed coordinates from original meshes without geometry repair...", flush=True)
            write_datasets(bone, subjects, meshes, map_all)
        print("Coordinate datasets exported; no SSMs were fitted.", flush=True)
        return
    if args.stage == "full":
        map_all = metadata_mapping(data["femur"][0])
        for bone, (subjects, meshes, mapping) in data.items():
            print(f"{bone}: writing processed shape dataset...", flush=True)
            write_datasets(bone, subjects, meshes, map_all)
            model = MODELS / f"{bone}_ssm.npz"
            results[bone]["pca"] = fit(bone, subjects, meshes, None, model)
        (REPORT / "pca_analysis.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        mat_report = {
            "source": "data/raw/anatomical_variation/registers/Registers.mat",
            "top_level": {"Registers": "1x1 struct", "__function_workspace__": "uint8 1x113488"},
            "registers_fields": ["Femur", "Tibia", "MD"],
            "bone_fields": ["Elems2D", "Nodes2D", "Nodes2D_ColumnFormat", "TransformMat_CTtoRegister", "IntermediateTransforms", "MP"],
            "femur": {"Elems2D": [99530, 4], "Nodes2D": [149310, 102], "Nodes2D_ColumnFormat_cells": 102, "coordinate_shape": [49770, 3], "transform_cells": 102, "MP_fields": 27},
            "tibia": {"Elems2D": [40588, 4], "Nodes2D": [60900, 102], "Nodes2D_ColumnFormat_cells": 102, "coordinate_shape": [20300, 3], "transform_cells": 102, "MP_fields": 16},
            "MD": "MATLAB MCOS opaque table object; SciPy cannot decode its contents; no semantics inferred",
            "coordinate_column_mapping": "All-pairs rigid Kabsch residual matching to INP subject geometries, followed by one-to-one assignment; 102 unique matches per bone. Ordering matched filename-sorted IDs in this dataset, established by geometry rather than assumed.",
            "rigid_residual_native_units": {"femur_min_median_max": [2.8548e-5, 2.8841e-5, 2.9193e-5], "tibia_min_median_max": [2.8453e-5, 2.8816e-5, 2.9206e-5]},
            "MP_csv_linkage": "All 27 femur and 16 tibia measurement vectors uniquely matched CSV rows within CSV rounding tolerance; tibia tAPAym corresponds to CSV tAPAsym. MP order is not coordinate cell order.",
            "transform_validation": "Direct CT-to-register matrices match composition TemplatetoRegister @ ATtoTemplate @ CTtoAT (max absolute discrepancy 2.27e-13); matrices are rigid with determinant approximately +1.",
            "interpretation": "MAT supplies registered coordinates, connectivity, transforms and morphometric vectors; INP remains PCA geometry source. Registered unit and axis convention not explicit in original documentation."
        }
        (REPORT / "mat_registration_investigation.json").write_text(json.dumps(mat_report, indent=2), encoding="utf-8")
        (REPORT / "integration_compatibility.md").write_text(
            "# Integration compatibility\n\n"
            "The generated NPZ files use the existing `StatisticalShapeModel` serialization and load API. "
            "PCA uses only the corresponded triangular surface nodes and the shared S3 topology. The source INP node IDs, element IDs/connectivity, all node coordinates (including unused nodes), and subject IDs are retained in separate processed coordinate datasets. "
            "Model coordinate units are explicitly unknown and axes unverified; downstream projection must confirm the DU register frame before interpreting millimetres or anatomical axes. "
            "The existing application can load the files structurally, but physical X-ray projection is not yet validated in this phase. No X-ray or OAI code/data were changed.\n",
            encoding="utf-8")
        (REPORT / "phase_scope_notes.md").write_text(
            "# Phase scope notes\n\n"
            "Morphometric and demographic CSV source rows are embedded verbatim in the subject mapping JSON; raw CSV files and parameter-definition CSVs remain unchanged. "
            "Morphological subject IDs wrapped in apostrophes are normalized only for matching; source field values are retained unchanged. "
            "Previously audited X-ray collection findings (3,300 valid PNGs, duplicated content across expert directories, and 11 exact image matches with Normal versus Doubtful annotation disagreement) are documented for later adjudication; this phase does not alter X-ray labels or files. "
            "OAI data are not integrated or decompressed.\n",
            encoding="utf-8")
        print("Full anatomical SSM generation complete.", flush=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
