"""Reconstruct 3D femur and/or tibia bone models from 2D knee X-ray image(s).

Examples:
    # AP-only real radiograph reconstruction (explicitly flagged underconstrained):
    python scripts/reconstruct.py \
        --image data/raw/example_knee.png \
        --bone both \
        --femur-ssm data/models/femur_ssm.npz \
        --tibia-ssm data/models/tibia_ssm.npz \
        --output-dir outputs/reconstructions/example

    # Calibrated bi-planar synthetic validation reconstruction:
    python scripts/reconstruct.py \
        --ap-image data/synthetic/projections/ap/sample_024_ap.png \
        --lateral-image data/synthetic/projections/lateral/sample_024_lateral.png \
        --geometry-json data/synthetic/metadata/sample_024_meta.json \
        --bone both \
        --femur-ssm data/models/femur_ssm.npz \
        --tibia-ssm data/models/tibia_ssm.npz \
        --output-dir outputs/reconstructions/sample_024
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig, ProjectionViewConfig, setup_logging
from src.coordinate_frames import transform_from_dict
from src.drr import DRRRenderer, ProjectionGeometry
from src.image_processing import load_grayscale_image, preprocess_xray
from src.mesh_utils import save_mesh, voxelize_meshes
from src.reconstruction import BonePose, KneeReconstructor
from src.ssm import StatisticalShapeModel
from src.visualization import (
    plot_optimization_convergence,
    plot_preprocessing_summary,
    plot_registration_comparison,
    render_3d_meshes,
)


def _geom_from_dict(d: Dict[str, Any], default_cfg: ProjectionViewConfig) -> ProjectionGeometry:
    cfg = ProjectionViewConfig(
        view_name=str(d.get("view_name", default_cfg.view_name)),
        projection_type=str(d.get("projection_type", default_cfg.projection_type)),
        image_width=int(d.get("image_width", default_cfg.image_width)),
        image_height=int(d.get("image_height", default_cfg.image_height)),
        pixel_spacing_mm=tuple(float(x) for x in d.get("pixel_spacing_mm", default_cfg.pixel_spacing_mm)),  # type: ignore
        source_to_detector_mm=float(d.get("source_to_detector_mm", default_cfg.source_to_detector_mm)),
        source_to_isocenter_mm=float(d.get("source_to_isocenter_mm", default_cfg.source_to_isocenter_mm)),
        beam_direction=tuple(float(x) for x in d.get("beam_direction", default_cfg.beam_direction)),  # type: ignore
        up_direction=tuple(float(x) for x in d.get("up_direction", default_cfg.up_direction)),  # type: ignore
        isocenter_mm=tuple(float(x) for x in d.get("isocenter_mm", default_cfg.isocenter_mm)),  # type: ignore
        is_calibrated=bool(d.get("is_calibrated", default_cfg.is_calibrated)),
        assumption_note=str(d.get("assumption_note", default_cfg.assumption_note)),
    )
    return ProjectionGeometry(cfg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D-3D knee bone reconstruction from planar X-rays.")
    parser.add_argument("--image", type=Path, default=None, help="Single X-ray image path (treated as --view).")
    parser.add_argument("--view", type=str, default="AP", choices=["AP", "Lateral"], help="View for --image.")
    parser.add_argument("--ap-image", type=Path, default=None, help="Target AP radiograph path.")
    parser.add_argument("--lateral-image", type=Path, default=None, help="Optional target Lateral radiograph path.")
    parser.add_argument("--bone", type=str, default="both", choices=["femur", "tibia", "both"])
    parser.add_argument("--femur-ssm", type=Path, default=Path("data/models/femur_ssm.npz"))
    parser.add_argument("--tibia-ssm", type=Path, default=Path("data/models/tibia_ssm.npz"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--geometry-json", type=Path, default=None, help="Optional JSON specifying calibrated projection geometry.")
    parser.add_argument("--model-frame-json", type=Path, default=None, help="Optional verified mapping from model coordinates into projection-world mm; applies identically to both bones.")
    parser.add_argument("--projection-type", type=str, default="perspective", choices=["perspective", "parallel"])
    parser.add_argument("--pixel-spacing", type=float, nargs=2, default=None, help="Detector pixel spacing (sx sy) in mm.")
    parser.add_argument("--sid", type=float, default=1000.0, help="Source-to-detector distance (mm).")
    parser.add_argument("--sod", type=float, default=750.0, help="Source-to-isocenter distance (mm).")
    parser.add_argument("--calibrated", action="store_true", help="Mark supplied projection geometry as calibrated.")
    parser.add_argument("--auto-roi", action="store_true", help="Apply heuristic knee ROI crop before preprocessing.")
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        default=None,
        metavar=("Y0", "X0", "Y1", "X1"),
        help="Optional manual ROI crop box (y0 x0 y1 x1) in pixels.",
    )
    parser.add_argument("--phase1-iter", type=int, default=25)
    parser.add_argument("--phase2-iter", type=int, default=35)
    parser.add_argument("--interactive-3d", action="store_true", help="Open interactive PyVista 3D viewer.")
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = PipelineConfig()
    setup_logging(
        level=args.log_level,
        log_file=cfg.paths.logs_dir / "reconstruct.log",
        logger_name=None,
    )
    logger = logging.getLogger("reconstruct")

    ap_path: Optional[Path] = args.ap_image
    lat_path: Optional[Path] = args.lateral_image
    if args.image is not None:
        if args.view == "AP" and ap_path is None:
            ap_path = args.image
        elif args.view == "Lateral" and lat_path is None:
            lat_path = args.image

    if ap_path is None and lat_path is None:
        logger.error("Provide --image or --ap-image (and optionally --lateral-image).")
        return 1

    femur_ssm = (
        StatisticalShapeModel.load(args.femur_ssm, expected_bone="femur")
        if args.bone in ("femur", "both")
        else None
    )
    tibia_ssm = (
        StatisticalShapeModel.load(args.tibia_ssm, expected_bone="tibia")
        if args.bone in ("tibia", "both")
        else None
    )

    model_frame = None
    if args.model_frame_json is not None:
        if not args.model_frame_json.is_file():
            logger.error("Model frame JSON not found: %s", args.model_frame_json)
            return 1
        with args.model_frame_json.open("r", encoding="utf-8") as f:
            model_frame = transform_from_dict(json.load(f))
        if not model_frame.verified_for_physical_projection:
            logger.error("Model frame mapping lacks explicit unit/axis verification evidence.")
            return 2

    for model in (femur_ssm, tibia_ssm):
        if model is not None and not model.has_verified_physical_frame and model_frame is None:
            logger.error(
                "Cannot run physical X-ray reconstruction with %s SSM: coordinate units/axes are not verified for the mm anatomical projection frame (%s).",
                model.bone_name,
                model.coordinate_system,
            )
            return 2

    # Configure explicit projection geometry (never silently claim calibration)
    geom_json: Dict[str, Any] = {}
    if args.geometry_json is not None:
        if not args.geometry_json.exists():
            logger.error("Geometry JSON not found: %s", args.geometry_json)
            return 1
        with args.geometry_json.open("r", encoding="utf-8") as f:
            raw_json = json.load(f)
        geom_json = raw_json.get("projection_geometry", raw_json)

    for vcfg in (cfg.ap_view, cfg.lateral_view):
        vcfg.projection_type = args.projection_type
        vcfg.source_to_detector_mm = float(args.sid)
        vcfg.source_to_isocenter_mm = float(args.sod)
        if args.pixel_spacing is not None:
            vcfg.pixel_spacing_mm = (float(args.pixel_spacing[0]), float(args.pixel_spacing[1]))
        if args.calibrated:
            vcfg.is_calibrated = True
            vcfg.assumption_note = "User-specified calibrated projection geometry."

    ap_geom = (
        _geom_from_dict(geom_json["ap"], cfg.ap_view)
        if "ap" in geom_json
        else ProjectionGeometry(cfg.ap_view)
    ) if ap_path is not None else None

    lat_geom = (
        _geom_from_dict(geom_json["lateral"], cfg.lateral_view)
        if "lateral" in geom_json
        else ProjectionGeometry(cfg.lateral_view)
    ) if lat_path is not None else None

    ap_raw = load_grayscale_image(ap_path) if ap_path is not None else None
    lat_raw = load_grayscale_image(lat_path) if lat_path is not None else None

    # Optional manual or auto ROI preprocessing check
    roi_tuple = tuple(int(v) for v in args.roi) if args.roi is not None else None
    ap_input = (
        preprocess_xray(ap_raw, config=cfg.image_processing, roi_box=roi_tuple, auto_roi=args.auto_roi)
        if ap_raw is not None
        else None
    )
    lat_input = (
        preprocess_xray(lat_raw, config=cfg.image_processing, roi_box=roi_tuple, auto_roi=args.auto_roi)
        if lat_raw is not None
        else None
    )

    cfg.optimization.phase1_max_iter = int(args.phase1_iter)
    cfg.optimization.phase2_max_iter = int(args.phase2_iter)

    reconstructor = KneeReconstructor(
        femur_ssm=femur_ssm,
        tibia_ssm=tibia_ssm,
        drr_config=cfg.drr,
        img_config=cfg.image_processing,
        opt_config=cfg.optimization,
        model_to_projection_transform=model_frame,
    )

    # Render initial (pre-optimization) DRRs at default anatomical centroids
    from src.mesh_utils import transform_mesh as _tf_mesh
    init_meshes = []
    if femur_ssm is not None:
        fm = femur_ssm.get_mean_mesh()
        if model_frame is not None:
            fm = model_frame.transform_mesh(fm)
            fc = (0.0, 0.0, 0.0)
        else:
            fc = femur_ssm.mean_anatomical_centroid
        init_meshes.append(_tf_mesh(fm, translation_mm=fc))
    if tibia_ssm is not None:
        tm = tibia_ssm.get_mean_mesh()
        if model_frame is not None:
            tm = model_frame.transform_mesh(tm)
            tc = (0.0, 0.0, 0.0)
        else:
            tc = tibia_ssm.mean_anatomical_centroid
        init_meshes.append(_tf_mesh(tm, translation_mm=tc))
    renderer = DRRRenderer(cfg.drr)
    init_vol = voxelize_meshes(
        meshes=init_meshes,
        spacing_mm=cfg.drr.voxel_spacing_mm,
        padding_mm=cfg.drr.volume_padding_mm,
        bone_attenuations=[cfg.drr.bone_attenuation] * len(init_meshes),
        background_attenuation=cfg.drr.background_attenuation,
    )
    init_drrs: Dict[str, np.ndarray] = {}
    if ap_geom is not None:
        init_drrs["AP"] = renderer.render_volume(init_vol, ap_geom).image
    if lat_geom is not None:
        init_drrs["Lateral"] = renderer.render_volume(init_vol, lat_geom).image

    logger.info("Running two-phase 2D-3D reconstruction (bone=%s)...", args.bone)
    result = reconstructor.reconstruct(
        ap_image=ap_input,
        ap_geometry=ap_geom,
        lateral_image=lat_input,
        lateral_geometry=lat_geom,
    )

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh_paths: Dict[str, str] = {}
    for bname, mesh in result.reconstructed_meshes.items():
        mp = out_dir / f"{bname}_reconstructed.stl"
        save_mesh(mesh, mp)
        mesh_paths[bname] = str(mp)

    drr_paths: Dict[str, str] = {}
    for vname, drr_res in result.reconstructed_drrs.items():
        png_p = out_dir / f"reconstructed_{vname.lower()}_drr.png"
        u8 = np.clip(drr_res.image * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(u8).save(png_p)
        np.save(out_dir / f"reconstructed_{vname.lower()}_drr.npy", drr_res.image)
        drr_paths[vname] = str(png_p)

        plot_preprocessing_summary(
            result.target_features[vname],
            out_dir / f"preprocessing_{vname.lower()}.png",
            title_prefix=f"Target {vname}",
        )
        plot_registration_comparison(
            target=result.target_features[vname],
            initial_drr=init_drrs[vname],
            final_drr=drr_res.image,
            output_path=out_dir / f"comparison_{vname.lower()}.png",
            view_name=vname,
        )

    result.save_history(out_dir)
    plot_optimization_convergence(result.history, out_dir / "convergence_curve.png")

    styles = []
    colors = {"femur": "ivory", "tibia": "lightsteelblue"}
    for bname, mesh in result.reconstructed_meshes.items():
        styles.append((mesh, colors.get(bname, "wheat"), 1.0, f"Reconstructed {bname.capitalize()}"))
    render_3d_meshes(
        styles,
        output_path=out_dir / "reconstructed_3d_knee.png",
        title="Reconstructed 3D Knee Model",
        interactive=args.interactive_3d,
    )

    models_for_run = [model for model in (femur_ssm, tibia_ssm) if model is not None]
    model_frame_ready = all(model.has_verified_physical_frame for model in models_for_run) or bool(
        model_frame and model_frame.verified_for_physical_projection
    )
    camera_geometry_ready = all(
        geom.config.is_calibrated for geom in (ap_geom, lat_geom) if geom is not None
    )
    meta = {
        "bone_mode": args.bone,
        "ap_image": str(ap_path) if ap_path else None,
        "lateral_image": str(lat_path) if lat_path else None,
        "is_underconstrained": result.is_underconstrained,
        "ap_calibrated": bool(ap_geom.config.is_calibrated) if ap_geom else None,
        "lateral_calibrated": bool(lat_geom.config.is_calibrated) if lat_geom else None,
        "physical_calibration_ready": model_frame_ready and camera_geometry_ready,
        "reconstruction_scope": (
            "physically calibrated geometry"
            if model_frame_ready and camera_geometry_ready
            else "exploratory registration with unverified model frame or assumed camera geometry"
        ),
        "projection_geometry": {
            view: geom.to_dict()
            for view, geom in (("AP", ap_geom), ("Lateral", lat_geom))
            if geom is not None
        },
        "model_coordinate_systems": {
            bone: model.coordinate_system
            for bone, model in (("femur", femur_ssm), ("tibia", tibia_ssm))
            if model is not None
        },
        "model_to_projection_frame": (
            {
                "scale_to_mm": model_frame.scale_to_mm,
                "rotation": np.asarray(model_frame.rotation, dtype=float).tolist(),
                "translation_mm": list(model_frame.translation_mm),
                "source_units": model_frame.source_units,
                "units_verified": model_frame.units_verified,
                "axes_verified": model_frame.axes_verified,
                "verification_evidence": model_frame.verification_evidence,
            }
            if model_frame is not None
            else None
        ),
        "roi_boxes": {
            vname: list(feat.roi_box)
            for vname, feat in result.target_features.items()
            if feat.roi_box is not None
        },
        "final_loss": result.final_loss,
        "warnings": result.warnings,
        "reconstructed_meshes": mesh_paths,
        "reconstructed_drrs": drr_paths,
        "optimized_poses": {
            b: {"translation_mm": list(p.translation_mm), "rotation_deg": list(p.rotation_deg)}
            for b, p in result.optimized_poses.items()
        },
        "optimized_coefficients": {b: c.tolist() for b, c in result.optimized_coefficients.items()},
    }
    with (out_dir / "reconstruction_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info("Reconstruction complete! Final loss=%.5f | Outputs saved to %s", result.final_loss, out_dir)
    for w in result.warnings:
        logger.warning("LIMITATION: %s", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
