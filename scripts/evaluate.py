"""Evaluate a 3D reconstruction (Workflow A with 3D GT vs Workflow B image-space only).

Example:
    python scripts/evaluate.py \
        --predicted outputs/reconstructions/sample_024 \
        --ground-truth data/synthetic/ground_truth \
        --output-dir outputs/metrics/sample_024
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ImageProcessingConfig, PipelineConfig, setup_logging
from src.evaluation import (
    BoneGeometricMetrics,
    Projection2DMetrics,
    SurfaceErrorMetrics,
    _deterministic_surface_sample,
    compute_2d_projection_metrics,
    compute_3d_surface_metrics,
    compute_geometric_measurements,
    compute_point_to_mesh_distances,
    save_evaluation_report,
)
from src.image_processing import load_grayscale_image, preprocess_xray
from src.mesh_utils import load_mesh
from src.visualization import plot_surface_error_distribution, render_3d_meshes


def _find_gt_mesh(gt_dir: Path, bone: str, sample_prefix: Optional[str]) -> Optional[Path]:
    if not gt_dir.exists():
        return None
    if sample_prefix:
        cand = gt_dir / f"{sample_prefix}_{bone}_gt.stl"
        if cand.exists():
            return cand
    matches = sorted(gt_dir.glob(f"*{bone}*gt*"))
    return matches[0] if matches else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 2D/3D knee reconstruction outputs.")
    parser.add_argument("--predicted", type=Path, required=True, help="Reconstruction output directory.")
    parser.add_argument("--ground-truth", type=Path, default=None, help="Optional 3D ground-truth directory.")
    parser.add_argument("--sample-id", type=str, default=None, help="Optional sample prefix (e.g. sample_024).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--units", type=str, default="mm", help="Coordinate units (report mm only if calibrated/synthetic mm).")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = PipelineConfig()
    setup_logging(
        level=args.log_level,
        log_file=cfg.paths.logs_dir / "evaluate.log",
        logger_name=None,
    )
    logger = logging.getLogger("evaluate")

    pred_dir: Path = args.predicted
    meta_path = pred_dir / "reconstruction_metadata.json"
    if not pred_dir.exists() or not meta_path.exists():
        logger.error("Predicted reconstruction metadata not found at %s", meta_path)
        return 1

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    # 1. 2D Projection Evaluation (applicable to BOTH synthetic and real workflows)
    roi_boxes = meta.get("roi_boxes", {}) or {}
    proj_metrics: List[Projection2DMetrics] = []
    for view_key, img_key in (("AP", "ap_image"), ("Lateral", "lateral_image")):
        target_path_str = meta.get(img_key)
        drr_npy = pred_dir / f"reconstructed_{view_key.lower()}_drr.npy"
        if target_path_str and Path(target_path_str).exists() and drr_npy.exists():
            drr_img = np.load(drr_npy)
            h, w = drr_img.shape[:2]
            roi_val = roi_boxes.get(view_key)
            roi_box = tuple(int(v) for v in roi_val) if roi_val and len(roi_val) == 4 else None
            proc = preprocess_xray(
                load_grayscale_image(target_path_str),
                config=ImageProcessingConfig(target_size=(h, w)),
                roi_box=roi_box,  # type: ignore[arg-type]
            )
            proj_metrics.append(compute_2d_projection_metrics(proc, drr_img, view_name=view_key))

    # 2. Morphometric measurements on reconstructed meshes
    geom_metrics: List[BoneGeometricMetrics] = []
    pred_meshes = {}
    for bone in ("femur", "tibia"):
        mpath = pred_dir / f"{bone}_reconstructed.stl"
        if mpath.exists():
            mesh = load_mesh(mpath, clean=True)
            pred_meshes[bone] = mesh
            geom_metrics.append(compute_geometric_measurements(mesh, bone_name=bone, units=args.units))

    # 3. 3D Surface Errors ONLY when paired 3D ground truth is supplied
    surface_metrics: List[SurfaceErrorMetrics] = []
    gt_meshes = {}
    dist_arrays: Dict[str, np.ndarray] = {}

    if args.ground_truth is not None and args.ground_truth.exists():
        sample_id = args.sample_id
        if sample_id is None and meta.get("ap_image"):
            stem = Path(meta["ap_image"]).stem
            if stem.endswith("_ap"):
                sample_id = stem[:-3]

        for bone, pred_mesh in pred_meshes.items():
            gt_path = _find_gt_mesh(args.ground_truth, bone, sample_id)
            if gt_path is not None:
                gt_mesh = load_mesh(gt_path, clean=True)
                gt_meshes[bone] = gt_mesh
                sm = compute_3d_surface_metrics(
                    pred_mesh, gt_mesh, bone_name=bone, units=args.units
                )
                surface_metrics.append(sm)
                pts = _deterministic_surface_sample(pred_mesh, num_points=1500, seed=42)
                dist_arrays[bone] = compute_point_to_mesh_distances(pts, gt_mesh)
    else:
        logger.info(
            "No 3D ground-truth directory provided/found; running real-image 2D & morphometric "
            "evaluation only (3D RMSE / Hausdorff will NOT be fabricated)."
        )

    workflow_type = "synthetic_3d_validated" if surface_metrics else "real_xray_image_space_only"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_p, csv_p = save_evaluation_report(
        output_dir=args.output_dir,
        workflow_type=workflow_type,
        projection_metrics=proj_metrics,
        geometric_metrics=geom_metrics,
        surface_metrics=surface_metrics if surface_metrics else None,
        extra_notes={
            "is_underconstrained": meta.get("is_underconstrained"),
            "warnings": meta.get("warnings", []),
        },
    )

    if dist_arrays:
        plot_surface_error_distribution(
            dist_arrays,
            args.output_dir / "surface_error_distribution.png",
            units=args.units,
        )
        overlay_styles = []
        for bone in pred_meshes:
            if bone in gt_meshes:
                overlay_styles.append((gt_meshes[bone], "seagreen", 0.35, f"GT {bone.capitalize()}"))
            overlay_styles.append((pred_meshes[bone], "crimson", 0.75, f"Pred {bone.capitalize()}"))
        render_3d_meshes(
            overlay_styles,
            output_path=args.output_dir / "gt_vs_predicted_3d.png",
            title="Ground Truth (Green) vs. Reconstructed (Red)",
        )

    logger.info("Evaluation finished (%s). Report: %s", workflow_type, json_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
