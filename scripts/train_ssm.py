"""Train a 3D Statistical Shape Model (SSM) for femur or tibia meshes.

Usage:
    python scripts/train_ssm.py --mesh-dir data/synthetic/meshes --bone femur --output data/models/femur_ssm.npz
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig, setup_logging
from src.mesh_utils import SUPPORTED_MESH_EXTENSIONS, load_mesh
from src.ssm import StatisticalShapeModel
from src.visualization import plot_pca_mode_variations, plot_ssm_variance, render_3d_meshes


def _discover_bone_meshes(mesh_dir: Path, bone: str, manifest_path: Path | None = None) -> List[Path]:
    """Discover meshes for ``bone``; if a dataset manifest exists, use only 'train' split."""
    if manifest_path is not None and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        train_paths = [
            Path(s["files"][f"{bone}_mesh"])
            for s in manifest.get("samples", [])
            if s.get("split") == "train" and f"{bone}_mesh" in s.get("files", {})
        ]
        if train_paths:
            return [p for p in train_paths if p.exists()]

    candidates = []
    for p in sorted(mesh_dir.iterdir()):
        if p.suffix.lower() in SUPPORTED_MESH_EXTENSIONS:
            name_low = p.stem.lower()
            if bone.lower() in name_low and "reference" not in name_low and "_gt" not in name_low:
                candidates.append(p)
    return candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a femur or tibia Statistical Shape Model.")
    parser.add_argument("--mesh-dir", type=Path, default=Path("data/synthetic/meshes"))
    parser.add_argument("--bone", type=str, required=True, choices=["femur", "tibia"])
    parser.add_argument("--output", type=Path, required=True, help="Output .npz SSM path.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON to restrict to train split.")
    parser.add_argument("--variance-threshold", type=float, default=0.95)
    parser.add_argument("--max-modes", type=int, default=None)
    parser.add_argument("--correspondence-method", type=str, default="icp_rbf", choices=["icp_rbf", "cpd"])
    parser.add_argument("--normalize-scale", action="store_true", help="Normalize scale during GPA.")
    parser.add_argument("--viz-dir", type=Path, default=Path("outputs/visualizations"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = PipelineConfig()
    setup_logging(
        level=args.log_level,
        log_file=cfg.paths.logs_dir / f"train_ssm_{args.bone}.log",
        logger_name=None,
    )
    logger = logging.getLogger("train_ssm")

    if not args.mesh_dir.exists():
        logger.error("Mesh directory does not exist: %s", args.mesh_dir)
        return 1

    manifest_path = args.manifest
    if manifest_path is None:
        candidate_manifest = args.mesh_dir.parent / "dataset_manifest.json"
        if candidate_manifest.exists():
            manifest_path = candidate_manifest

    mesh_paths = _discover_bone_meshes(args.mesh_dir, args.bone, manifest_path=manifest_path)
    if len(mesh_paths) < 2:
        logger.error("Found %d meshes for '%s' in %s; at least 2 are required.", len(mesh_paths), args.bone, args.mesh_dir)
        return 1

    logger.info("Loading %d training meshes for %s SSM...", len(mesh_paths), args.bone)
    meshes = [load_mesh(p, clean=True) for p in mesh_paths]
    names = [p.stem for p in mesh_paths]

    ssm, diagnostics = StatisticalShapeModel.fit_from_meshes(
        bone_name=args.bone,
        meshes=meshes,
        mesh_names=names,
        correspondence_method=args.correspondence_method,
        gpa_normalize_scale=args.normalize_scale,
        variance_threshold=args.variance_threshold,
        max_modes=args.max_modes,
        seed=args.seed,
    )

    ssm.save(args.output)

    args.viz_dir.mkdir(parents=True, exist_ok=True)
    diag_json = args.viz_dir / f"{args.bone}_ssm_diagnostics.json"
    with diag_json.open("w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)

    plot_ssm_variance(ssm, args.viz_dir / f"{args.bone}_ssm_variance.png")
    plot_pca_mode_variations(ssm, args.viz_dir / f"{args.bone}_ssm_modes.png", max_modes=min(3, ssm.num_modes))
    render_3d_meshes(
        [(ssm.get_mean_mesh(), "tan", 1.0, f"Mean {args.bone.capitalize()}")],
        output_path=args.viz_dir / f"{args.bone}_mean_shape.png",
        title=f"Mean {args.bone.capitalize()} Shape",
    )

    logger.info(
        "Trained %s SSM: %d vertices, %d retained modes (cum var = %.2f%%). Diagnostics saved to %s",
        args.bone,
        ssm.num_vertices,
        ssm.num_modes,
        ssm.cumulative_variance_ratio[-1] * 100.0,
        diag_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
