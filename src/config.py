"""Centralized configuration and logging for the 3D knee reconstruction pipeline.

Coordinate System Convention (Right-Handed Anatomical / World Frame, units in mm):
    +X : Lateral (right) / -X : Medial (left)
    +Y : Anterior (front) / -Y : Posterior (back)
    +Z : Superior (proximal) / -Z : Inferior (distal)

Rotation Convention:
    Intrinsic XYZ Euler angles (or extrinsic ZYX) in degrees/radians as explicitly
    parameterized via ``scipy.spatial.transform.Rotation`` with order ``'xyz'``.
    Rigid transformation order: ``p_world = R @ p_local + t``.

Image Pixel Coordinates:
    Origin at top-left (row=0, col=0), where ``col`` (u) increases left-to-right
    and ``row`` (v) increases top-to-bottom (so +Z superior points toward row=0).
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PathsConfig:
    """Filesystem paths used across the pipeline."""

    project_root: Path = DEFAULT_PROJECT_ROOT
    raw_data_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "data" / "raw" / "digital-knee-x-ray-images")
    synthetic_data_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "data" / "synthetic")
    processed_data_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "data" / "processed")
    models_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "data" / "models")
    outputs_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "outputs")
    reconstructions_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "outputs" / "reconstructions")
    visualizations_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "outputs" / "visualizations")
    metrics_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "outputs" / "metrics")
    logs_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "outputs" / "logs")

    def ensure_directories(self) -> None:
        """Create output and data directories if they do not exist."""
        for p in (
            self.raw_data_dir,
            self.synthetic_data_dir,
            self.processed_data_dir,
            self.models_dir,
            self.outputs_dir,
            self.reconstructions_dir,
            self.visualizations_dir,
            self.metrics_dir,
            self.logs_dir,
        ):
            Path(p).mkdir(parents=True, exist_ok=True)


@dataclass
class CoordinateSystemConfig:
    """Documents the coordinate frame, units, and rotation conventions."""

    name: str = "Anatomical_XYZ_RightHanded"
    units: str = "mm"
    x_axis: str = "+X Lateral / -X Medial"
    y_axis: str = "+Y Anterior / -Y Posterior"
    z_axis: str = "+Z Superior (Proximal) / -Z Inferior (Distal)"
    euler_order: str = "xyz"
    euler_intrinsic: bool = False
    transform_order: str = "scale -> rotate -> translate"


@dataclass
class SSMConfig:
    """Configuration for shape correspondence, GPA, and PCA-based SSM."""

    variance_threshold: float = 0.95
    max_modes: Optional[int] = None
    gpa_normalize_scale: bool = False
    gpa_max_iter: int = 50
    gpa_tol: float = 1e-6
    correspondence_method: str = "icp_rbf"
    correspondence_max_icp_iter: int = 40
    correspondence_rbf_smoothing: float = 1.0
    coeff_sigma_bound: float = 3.0
    random_seed: int = 42


@dataclass
class ProjectionViewConfig:
    """Calibrated or assumed X-ray projection camera geometry for a single view."""

    view_name: str = "AP"
    projection_type: str = "perspective"  # "perspective" or "parallel"
    image_width: int = 128
    image_height: int = 128
    pixel_spacing_mm: Tuple[float, float] = (3.2, 3.2)
    source_to_detector_mm: float = 1000.0
    source_to_isocenter_mm: float = 750.0
    # View direction unit vector from source toward detector
    # AP: beam travels +Y -> -Y (source anterior, detector posterior)
    # Lateral: beam travels +X -> -X (source lateral, detector medial)
    beam_direction: Tuple[float, float, float] = (0.0, -1.0, 0.0)
    up_direction: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    isocenter_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    is_calibrated: bool = False
    assumption_note: str = (
        "Default assumed projection geometry; not calibrated to clinical radiographs."
    )


@dataclass
class DRRConfig:
    """Configuration for voxelization and Digitally Reconstructed Radiograph rendering."""

    voxel_spacing_mm: Tuple[float, float, float] = (2.0, 2.0, 2.0)
    volume_padding_mm: float = 15.0
    # Synthetic linear attenuation coefficient (1/mm) - NOT clinical Hounsfield units
    bone_attenuation: float = 0.025
    background_attenuation: float = 0.0
    incident_intensity: float = 1.0
    ray_step_mm: float = 2.0
    backend: str = "cpu_raycast"  # "cpu_raycast", "simpleitk", or "tigre"
    normalize_output: bool = True
    invert_intensity: bool = True  # Higher bone attenuation -> brighter bone (radiograph-like)


@dataclass
class ImageProcessingConfig:
    """Configuration for 2D X-ray preprocessing and contour/edge extraction."""

    target_size: Tuple[int, int] = (128, 128)  # (height, width)
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    denoise_method: str = "gaussian"  # "gaussian", "median", "bilateral", "none"
    gaussian_sigma: float = 1.0
    median_kernel_size: int = 3
    canny_low_threshold: float = 0.08
    canny_high_threshold: float = 0.22
    canny_auto: bool = True
    morph_kernel_size: int = 3
    min_contour_points: int = 12


@dataclass
class LossWeightsConfig:
    """Weights for the combined 2D-3D registration objective.

    L_total = w_contour * L_contour + w_edge * L_edge + w_gradient * L_gradient
              + w_shape * L_shape + w_pose * L_pose
    """

    w_contour: float = 1.0  # Distance-transform / Chamfer mismatch of bone edges
    w_edge: float = 0.5  # Weighted edge alignment loss
    w_gradient: float = 0.4  # Normalized gradient correlation disagreement
    w_shape: float = 0.02  # Mahalanobis / prior penalty on normalized PCA coefficients
    w_pose: float = 0.001  # Weak prior penalty on excessive pose deviation
    w_joint: float = 0.002  # Soft prior preserving paired femur/tibia pose while allowing image-driven gap changes


@dataclass
class OptimizationConfig:
    """Configuration for two-phase coarse-to-fine 2D-3D registration."""

    method: str = "L-BFGS-B"
    phase1_max_iter: int = 25
    phase1_n_modes: int = 3
    phase1_drr_size: Tuple[int, int] = (64, 64)
    phase1_voxel_spacing_mm: Tuple[float, float, float] = (3.0, 3.0, 3.0)
    phase1_weights: LossWeightsConfig = field(
        default_factory=lambda: LossWeightsConfig(
            w_contour=1.0, w_edge=0.5, w_gradient=0.2, w_shape=0.02, w_pose=0.001
        )
    )
    phase2_max_iter: int = 35
    phase2_n_modes: int = 8
    phase2_drr_size: Tuple[int, int] = (96, 96)
    phase2_voxel_spacing_mm: Tuple[float, float, float] = (2.2, 2.2, 2.2)
    phase2_weights: LossWeightsConfig = field(
        default_factory=lambda: LossWeightsConfig(
            w_contour=0.8, w_edge=0.5, w_gradient=0.6, w_shape=0.015, w_pose=0.0005
        )
    )
    translation_bounds_mm: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (-35.0, 35.0),
        (-35.0, 35.0),
        (-35.0, 35.0),
    )
    rotation_bounds_deg: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (-25.0, 25.0),
        (-25.0, 25.0),
        (-25.0, 25.0),
    )
    coeff_sigma_bound: float = 3.0
    phase1_fd_step: float = 0.25  # ~2.5 mm / 2.5 deg / 0.25 sigma for coarse voxel grid
    phase2_fd_step: float = 0.10  # ~1.0 mm / 1.0 deg / 0.10 sigma for fine voxel grid
    fd_step: float = 0.15
    ftol: float = 1e-5
    gtol: float = 1e-4


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all pipeline stages."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    coordinates: CoordinateSystemConfig = field(default_factory=CoordinateSystemConfig)
    ssm: SSMConfig = field(default_factory=SSMConfig)
    ap_view: ProjectionViewConfig = field(
        default_factory=lambda: ProjectionViewConfig(
            view_name="AP",
            beam_direction=(0.0, -1.0, 0.0),
            up_direction=(0.0, 0.0, 1.0),
        )
    )
    lateral_view: ProjectionViewConfig = field(
        default_factory=lambda: ProjectionViewConfig(
            view_name="Lateral",
            beam_direction=(-1.0, 0.0, 0.0),
            up_direction=(0.0, 0.0, 1.0),
        )
    )
    drr: DRRConfig = field(default_factory=DRRConfig)
    image_processing: ImageProcessingConfig = field(default_factory=ImageProcessingConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    random_seed: int = 42
    log_level: str = "INFO"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        def _convert(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            return obj

        return _convert(asdict(self))

    def save_json(self, path: Path) -> None:
        """Save configuration as a formatted JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: Path) -> "PipelineConfig":
        """Load configuration overrides from JSON (missing keys keep defaults)."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = cls()
        if "random_seed" in data:
            cfg.random_seed = int(data["random_seed"])
        if "log_level" in data:
            cfg.log_level = str(data["log_level"])
        for section, target in (
            ("ssm", cfg.ssm),
            ("drr", cfg.drr),
            ("image_processing", cfg.image_processing),
            ("ap_view", cfg.ap_view),
            ("lateral_view", cfg.lateral_view),
        ):
            if isinstance(data.get(section), dict):
                for k, v in data[section].items():
                    if hasattr(target, k):
                        cur = getattr(target, k)
                        setattr(target, k, tuple(v) if isinstance(cur, tuple) and isinstance(v, list) else v)
        if isinstance(data.get("optimization"), dict):
            opt_data = data["optimization"]
            for k, v in opt_data.items():
                if k in ("phase1_weights", "phase2_weights") and isinstance(v, dict):
                    w_obj = getattr(cfg.optimization, k)
                    for wk, wv in v.items():
                        if hasattr(w_obj, wk):
                            setattr(w_obj, wk, float(wv))
                elif hasattr(cfg.optimization, k):
                    cur = getattr(cfg.optimization, k)
                    if isinstance(cur, tuple) and isinstance(v, list):
                        setattr(cfg.optimization, k, tuple(tuple(x) if isinstance(x, list) else x for x in v))
                    else:
                        setattr(cfg.optimization, k, v)
        return cfg


def setup_logging(
    level: str | int = logging.INFO,
    log_file: Optional[Path] = None,
    logger_name: Optional[str] = None,
) -> logging.Logger:
    """Configure consistent logging across CLI scripts and library modules."""
    if isinstance(level, str):
        numeric_level = getattr(logging, level.upper(), logging.INFO)
    else:
        numeric_level = level

    logger = logging.getLogger(logger_name)
    logger.setLevel(numeric_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing_files = {
            getattr(h, "baseFilename", None) for h in logger.handlers
        }
        if str(log_path.resolve()) not in existing_files:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
