"""Run the active experimental fitter on representative Digital Knee X-rays.

This validation writes only generated review artifacts under
``outputs/reconstructions/real_image_validation``. It never edits source images
or SSM files.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ImageProcessingConfig  # noqa: E402
from src.experimental_fitting import fit_single_view  # noqa: E402
from src.image_processing import preprocess_xray  # noqa: E402
from src.ssm import StatisticalShapeModel  # noqa: E402


def main() -> None:
    image_root = ROOT / "data" / "raw" / "digital_knee_xray"
    output_dir = ROOT / "outputs" / "reconstructions" / "real_image_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / "data" / "models"
    ssms = {
        bone: StatisticalShapeModel.load(model_dir / f"{bone}_ssm.npz", expected_bone=bone)
        for bone in ("femur", "tibia")
    }

    records: list[dict[str, Any]] = []
    fitted_meshes: dict[str, dict[str, trimesh.Trimesh]] = {}
    for grade in ("0Normal", "1Doubtful", "2Mild", "3Moderate", "4Severe"):
        candidates = sorted(image_root.glob(f"**/{grade}/*.png"))
        if not candidates:
            records.append({"grade_folder": grade, "error": "No PNG images found."})
            continue

        failures: list[str] = []
        result = None
        for image_path in candidates[:12]:
            try:
                processed = preprocess_xray(
                    image_path,
                    config=ImageProcessingConfig(target_size=(128, 128)),
                    auto_roi=True,
                )
                fit = fit_single_view(processed, ssms, max_iter=12)
                result = (image_path, processed, fit)
                break
            except Exception as exc:  # Keep trying other images in the same grade.
                failures.append(f"{image_path.name}: {type(exc).__name__}: {exc}")
        if result is None:
            records.append({"grade_folder": grade, "errors": failures})
            continue

        image_path, processed, fit = result
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{grade}_{image_path.stem}").strip("_")
        image_dir = output_dir / slug
        image_dir.mkdir(parents=True, exist_ok=True)
        processed_path = image_dir / "preprocessed.png"
        from PIL import Image

        Image.fromarray(np.clip(processed.preprocessed * 255, 0, 255).astype(np.uint8)).save(processed_path)
        overlay_path = image_dir / "fit_overlay.png"
        Image.fromarray(fit.overlay).save(overlay_path)

        mesh_files: dict[str, str] = {}
        output_centroids: dict[str, list[float]] = {}
        stl_checks: dict[str, dict[str, int]] = {}
        for bone, mesh in fit.meshes.items():
            filename = f"{slug}_{bone}_reconstructed.stl"
            mesh_path = output_dir / filename
            mesh.export(mesh_path, file_type="stl")
            loaded = trimesh.load(mesh_path, force="mesh", process=False)
            if len(loaded.vertices) < 3 or len(loaded.faces) == 0:
                raise RuntimeError(f"STL reload validation failed: {mesh_path}")
            mesh_files[bone] = filename
            output_centroids[bone] = np.asarray(mesh.vertices).mean(axis=0).tolist()
            stl_checks[bone] = {
                "reloaded_vertices": int(len(loaded.vertices)),
                "reloaded_triangles": int(len(loaded.faces)),
            }
        centroid_delta = (
            np.asarray(output_centroids["femur"]) - np.asarray(output_centroids["tibia"])
        )

        evidence_files: dict[str, str] = {}
        for bone, evidence in fit.evidence_masks.items():
            evidence_path = image_dir / f"{bone}_edge_evidence.png"
            Image.fromarray(evidence.astype(np.uint8) * 255).save(evidence_path)
            evidence_files[bone] = str(evidence_path.relative_to(ROOT))

        fitted_meshes[grade] = fit.meshes
        records.append(
            {
                "grade_folder": grade,
                "input_image": str(image_path.relative_to(ROOT)),
                "roi_box_pixels": list(processed.roi_box) if processed.roi_box else None,
                "preprocessed_image": str(processed_path.relative_to(ROOT)),
                "fit_overlay": str(overlay_path.relative_to(ROOT)),
                "edge_count": fit.image_features["edge_count"],
                "femur_evidence_pixels": int(np.count_nonzero(fit.evidence_masks["femur"])),
                "tibia_evidence_pixels": int(np.count_nonzero(fit.evidence_masks["tibia"])),
                "femur_image_bbox": fit.image_features["bone_regions"]["femur"],
                "tibia_image_bbox": fit.image_features["bone_regions"]["tibia"],
                "initial_objective": fit.initial_objective,
                "final_objective": fit.final_objective,
                "initial_parameters": fit.initial_parameters,
                "optimized_parameters": fit.parameters,
                "shared_knee_pose": fit.positioning["shared_knee_pose"],
                "tibia_relative_pose": fit.positioning["tibia_relative_pose"],
                "relative_tibia_rotation_degrees_about_unverified_y_axis": float(
                    np.degrees(fit.positioning["tibia_relative_pose"][2])
                ),
                "observed_joint_gap_px": fit.positioning.get("observed_joint_gap_px"),
                "projected_joint_gap_px": fit.positioning.get("projected_joint_gap_px"),
                "paired_source_centroid_delta_femur_minus_tibia_native_units": fit.positioning.get(
                    "paired_centroid_delta_femur_minus_tibia_native_units"
                ),
                "output_mesh_centroids_native_units": output_centroids,
                "output_mesh_centroid_delta_femur_minus_tibia_native_units": centroid_delta.tolist(),
                "output_mesh_centroid_separation_native_units": float(np.linalg.norm(centroid_delta)),
                "mesh_files": mesh_files,
                "bone_edge_evidence_files": evidence_files,
                "stl_reload_checks": stl_checks,
                "warnings": fit.warnings,
            }
        )
        print(
            f"{grade}: {image_path.name} loss {fit.initial_objective:.5f} -> "
            f"{fit.final_objective:.5f}, gap {fit.positioning.get('observed_joint_gap_px')} -> "
            f"{fit.positioning.get('projected_joint_gap_px')} px",
            flush=True,
        )

    for index, first in enumerate(records):
        grade_a = first.get("grade_folder")
        if grade_a not in fitted_meshes:
            continue
        for second in records[index + 1 :]:
            grade_b = second.get("grade_folder")
            if grade_b not in fitted_meshes:
                continue
            for bone in ("femur", "tibia"):
                a = np.asarray(fitted_meshes[grade_a][bone].vertices)
                b = np.asarray(fitted_meshes[grade_b][bone].vertices)
                delta = a - b
                first.setdefault("pairwise_mesh_vertex_rms_native_units", {}).setdefault(bone, {})[
                    grade_b
                ] = float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))

    summary = {
        "validation_scope": "Uncalibrated research fit; not clinical validation.",
        "preprocessing_matches_active_launcher": "preprocess_xray(..., auto_roi=True, target_size=(128, 128))",
        "images": records,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved validation summary: {summary_path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
