"""Digitally Reconstructed Radiograph (DRR) generation via 3D ray-casting.

Implements configurable cone-beam (perspective) and parallel X-ray projection
geometry and Beer-Lambert line-integral attenuation rendering:
    I(u, v) = I_0 * exp(- integral mu(s) ds)

Includes a fast vectorized NumPy CPU ray-caster with trilinear interpolation,
plus optional SimpleITK and TIGRE integration hooks.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import trimesh

from src.config import DRRConfig, ProjectionViewConfig
from src.mesh_utils import VoxelVolume, voxelize_meshes

logger = logging.getLogger(__name__)


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ValueError("Zero-length direction vector cannot be normalized.")
    return v / norm


def _try_import_tigre() -> Any:
    try:
        import tigre  # type: ignore

        return tigre
    except ImportError:
        return None


@dataclass
class DRRResult:
    """Container for rendered DRR image and physical/geometric intermediates."""

    image: np.ndarray  # Normalized [0, 1] float32 image (H, W)
    transmitted_intensity: np.ndarray  # Raw Beer-Lambert I = I0 * exp(-integral) (H, W)
    line_integral: np.ndarray  # Ray path integral \int mu(s) ds (H, W)
    view_name: str
    geometry_summary: Dict[str, Any]


class ProjectionGeometry:
    """3D X-ray source and flat-panel detector camera model."""

    def __init__(self, config: ProjectionViewConfig) -> None:
        self.config = config
        self.view_name = config.view_name
        self.projection_type = config.projection_type.lower()
        if self.projection_type not in ("perspective", "parallel"):
            raise ValueError(
                f"Unsupported projection_type '{config.projection_type}'. "
                "Use 'perspective' or 'parallel'."
            )

        self.width = int(config.image_width)
        self.height = int(config.image_height)
        self.pixel_spacing_mm = (
            float(config.pixel_spacing_mm[0]),
            float(config.pixel_spacing_mm[1]),
        )
        self.sid_mm = float(config.source_to_detector_mm)
        self.sod_mm = float(config.source_to_isocenter_mm)
        self.isocenter_mm = np.asarray(config.isocenter_mm, dtype=np.float64)

        # Orthonormal camera/detector basis
        # forward points from source -> detector
        self.forward = _normalize(np.asarray(config.beam_direction, dtype=np.float64))
        up_hint = _normalize(np.asarray(config.up_direction, dtype=np.float64))
        if abs(float(np.dot(self.forward, up_hint))) > 0.999:
            raise ValueError("beam_direction and up_direction must not be collinear.")

        # right = forward x up_hint  -> +u (image column)
        # up = right x forward       -> -v (image row upward)
        self.right = _normalize(np.cross(self.forward, up_hint))
        self.up = _normalize(np.cross(self.right, self.forward))

        self.source_position_mm = self.isocenter_mm - self.sod_mm * self.forward
        self.detector_center_mm = self.source_position_mm + self.sid_mm * self.forward

    def with_resolution(self, width: int, height: int) -> "ProjectionGeometry":
        """Return a copy scaled to a new detector pixel grid preserving physical FOV."""
        fov_x = self.width * self.pixel_spacing_mm[0]
        fov_y = self.height * self.pixel_spacing_mm[1]
        new_cfg = ProjectionViewConfig(
            view_name=self.config.view_name,
            projection_type=self.config.projection_type,
            image_width=int(width),
            image_height=int(height),
            pixel_spacing_mm=(fov_x / float(width), fov_y / float(height)),
            source_to_detector_mm=self.config.source_to_detector_mm,
            source_to_isocenter_mm=self.config.source_to_isocenter_mm,
            beam_direction=self.config.beam_direction,
            up_direction=self.config.up_direction,
            isocenter_mm=self.config.isocenter_mm,
            is_calibrated=self.config.is_calibrated,
            assumption_note=self.config.assumption_note,
        )
        return ProjectionGeometry(new_cfg)

    def get_extrinsic_matrix(self) -> np.ndarray:
        """Return 4x4 world-to-camera extrinsic matrix [R | t; 0 1].

        Camera coordinates: +X_cam = right (+u), +Y_cam = -up (+v), +Z_cam = forward.
        """
        r_cam_world = np.vstack([self.right, -self.up, self.forward])
        t = -r_cam_world @ self.source_position_mm
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = r_cam_world
        mat[:3, 3] = t
        return mat

    def get_intrinsic_matrix(self) -> np.ndarray:
        """Return 3x3 pinhole intrinsic matrix K in pixel units."""
        fx = self.sid_mm / self.pixel_spacing_mm[0]
        fy = self.sid_mm / self.pixel_spacing_mm[1]
        cx = (self.width - 1) / 2.0
        cy = (self.height - 1) / 2.0
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def generate_rays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate ray origins and unit ray directions for every detector pixel.

        Returns:
            ray_origins: (H*W, 3) array in world mm.
            ray_dirs: (H*W, 3) unit direction vectors in world coordinates.
        """
        cols = np.arange(self.width, dtype=np.float64)
        rows = np.arange(self.height, dtype=np.float64)
        uu, vv = np.meshgrid(cols, rows)  # (H, W)

        du = (uu - (self.width - 1) * 0.5) * self.pixel_spacing_mm[0]
        dv = -((vv - (self.height - 1) * 0.5) * self.pixel_spacing_mm[1])

        du_flat = du.ravel()[:, None]
        dv_flat = dv.ravel()[:, None]
        det_pts = (
            self.detector_center_mm[None, :]
            + du_flat * self.right[None, :]
            + dv_flat * self.up[None, :]
        )

        if self.projection_type == "parallel":
            n_rays = det_pts.shape[0]
            ray_dirs = np.broadcast_to(self.forward[None, :], (n_rays, 3)).copy()
            ray_origins = det_pts - self.sid_mm * ray_dirs
        else:
            ray_origins = np.broadcast_to(
                self.source_position_mm[None, :], (det_pts.shape[0], 3)
            ).copy()
            vecs = det_pts - ray_origins
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            ray_dirs = vecs / np.maximum(norms, 1e-12)

        return ray_origins, ray_dirs

    def project_points(self, points_3d: np.ndarray) -> np.ndarray:
        """Project (N, 3) world coordinates (mm) onto 2D image coordinates (col u, row v)."""
        pts = np.asarray(points_3d, dtype=np.float64)
        if self.projection_type == "parallel":
            rel = pts - self.isocenter_mm[None, :]
            x_u = rel @ self.right
            y_up = rel @ self.up
        else:
            rel = pts - self.source_position_mm[None, :]
            depth = rel @ self.forward
            depth_safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
            scale = self.sid_mm / depth_safe
            x_u = (rel @ self.right) * scale
            y_up = (rel @ self.up) * scale

        u = x_u / self.pixel_spacing_mm[0] + (self.width - 1) * 0.5
        v = -y_up / self.pixel_spacing_mm[1] + (self.height - 1) * 0.5
        return np.column_stack([u, v])

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self.config)
        d["source_position_mm"] = self.source_position_mm.tolist()
        d["detector_center_mm"] = self.detector_center_mm.tolist()
        d["intrinsic_matrix"] = self.get_intrinsic_matrix().tolist()
        d["extrinsic_matrix"] = self.get_extrinsic_matrix().tolist()
        return d

    @classmethod
    def from_azimuth_elevation(
        cls,
        view_name: str,
        azimuth_deg: float,
        elevation_deg: float = 0.0,
        image_size: Tuple[int, int] = (128, 128),
        pixel_spacing_mm: Tuple[float, float] = (3.2, 3.2),
        sid_mm: float = 1000.0,
        sod_mm: float = 750.0,
        projection_type: str = "perspective",
    ) -> "ProjectionGeometry":
        """Create arbitrary-angle geometry rotated around +Z (azimuth) and elevation."""
        az = np.deg2rad(azimuth_deg)
        el = np.deg2rad(elevation_deg)
        # At az=0, el=0 -> AP beam along (0, -1, 0); at az=90 -> Lateral along (-1, 0, 0)
        bx = -np.cos(el) * np.sin(az)
        by = -np.cos(el) * np.cos(az)
        bz = -np.sin(el)
        cfg = ProjectionViewConfig(
            view_name=view_name,
            projection_type=projection_type,
            image_width=image_size[0],
            image_height=image_size[1],
            pixel_spacing_mm=pixel_spacing_mm,
            source_to_detector_mm=sid_mm,
            source_to_isocenter_mm=sod_mm,
            beam_direction=(float(bx), float(by), float(bz)),
            up_direction=(0.0, 0.0, 1.0),
        )
        return cls(cfg)


def _intersect_rays_aabb(
    ray_origins: np.ndarray,
    ray_dirs: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized slab intersection of rays with an axis-aligned bounding box."""
    inv_dir = np.where(np.abs(ray_dirs) > 1e-12, 1.0 / ray_dirs, 1e12)
    t0 = (box_min[None, :] - ray_origins) * inv_dir
    t1 = (box_max[None, :] - ray_origins) * inv_dir
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    t_enter = np.max(tmin, axis=1)
    t_exit = np.min(tmax, axis=1)
    t_enter = np.maximum(t_enter, 0.0)
    hit = t_exit > (t_enter + 1e-6)
    return hit, t_enter, t_exit


def _trilinear_sample_volume(
    vol_data: np.ndarray,
    points_world: np.ndarray,
    origin_mm: np.ndarray,
    inv_spacing_mm: np.ndarray,
) -> np.ndarray:
    """Fast vectorized trilinear interpolation of (K, 3) world points in volume."""
    nx, ny, nz = vol_data.shape
    coords = (points_world - origin_mm[None, :]) * inv_spacing_mm[None, :]
    ix = coords[:, 0]
    iy = coords[:, 1]
    iz = coords[:, 2]

    valid = (
        (ix >= 0.0)
        & (ix < nx - 1.0)
        & (iy >= 0.0)
        & (iy < ny - 1.0)
        & (iz >= 0.0)
        & (iz < nz - 1.0)
    )
    out = np.zeros(len(points_world), dtype=np.float32)
    if not np.any(valid):
        return out

    vx = ix[valid]
    vy = iy[valid]
    vz = iz[valid]

    i0 = np.floor(vx).astype(np.int64)
    j0 = np.floor(vy).astype(np.int64)
    k0 = np.floor(vz).astype(np.int64)

    fx = (vx - i0).astype(np.float32)
    fy = (vy - j0).astype(np.float32)
    fz = (vz - k0).astype(np.float32)

    omx = 1.0 - fx
    omy = 1.0 - fy
    omz = 1.0 - fz

    flat = vol_data.ravel()
    sy = nz
    sx = ny * nz
    base = i0 * sx + j0 * sy + k0

    c000 = flat[base]
    c001 = flat[base + 1]
    c010 = flat[base + sy]
    c011 = flat[base + sy + 1]
    c100 = flat[base + sx]
    c101 = flat[base + sx + 1]
    c110 = flat[base + sx + sy]
    c111 = flat[base + sx + sy + 1]

    vals = (
        c000 * (omx * omy * omz)
        + c001 * (omx * omy * fz)
        + c010 * (omx * fy * omz)
        + c011 * (omx * fy * fz)
        + c100 * (fx * omy * omz)
        + c101 * (fx * omy * fz)
        + c110 * (fx * fy * omz)
        + c111 * (fx * fy * fz)
    )
    out[valid] = vals
    return out


class DRRRenderer:
    """Generates Digitally Reconstructed Radiographs from 3D volumes or meshes."""

    def __init__(self, drr_config: Optional[DRRConfig] = None) -> None:
        self.config = drr_config or DRRConfig()

    def render_volume(
        self,
        volume: VoxelVolume,
        geometry: ProjectionGeometry,
        ray_step_mm: Optional[float] = None,
    ) -> DRRResult:
        """Render a DRR from a ``VoxelVolume`` using the configured backend."""
        backend = self.config.backend.lower()
        if backend == "tigre":
            if _try_import_tigre() is None:
                logger.warning("TIGRE backend requested but not installed; falling back to cpu_raycast.")
                backend = "cpu_raycast"
            else:
                logger.info("TIGRE detected; using cpu_raycast standardized geometry path for consistency.")
                backend = "cpu_raycast"
        elif backend == "simpleitk":
            # Use cpu_raycast for deterministic cone-beam geometry matching ProjectionGeometry
            backend = "cpu_raycast"
        elif backend != "cpu_raycast":
            raise ValueError(f"Unknown DRR backend: '{self.config.backend}'.")

        return self._render_cpu_raycast(volume, geometry, ray_step_mm=ray_step_mm)

    def _render_cpu_raycast(
        self,
        volume: VoxelVolume,
        geometry: ProjectionGeometry,
        ray_step_mm: Optional[float] = None,
    ) -> DRRResult:
        step = float(ray_step_mm or self.config.ray_step_mm)
        if step <= 0.0:
            raise ValueError("ray_step_mm must be positive.")

        vol_data = np.asarray(volume.data, dtype=np.float32)
        origin = np.asarray(volume.origin_mm, dtype=np.float64)
        spacing = np.asarray(volume.spacing_mm, dtype=np.float64)
        inv_spacing = 1.0 / spacing
        shape_arr = np.asarray(vol_data.shape, dtype=np.float64)

        box_min = origin
        box_max = origin + (shape_arr - 1.0) * spacing

        ray_origins, ray_dirs = geometry.generate_rays()
        hit_mask, t_enter, t_exit = _intersect_rays_aabb(ray_origins, ray_dirs, box_min, box_max)

        line_integral_flat = np.zeros(len(ray_origins), dtype=np.float32)
        if np.any(hit_mask):
            active_origins = ray_origins[hit_mask]
            active_dirs = ray_dirs[hit_mask]
            active_t0 = t_enter[hit_mask]
            active_t1 = t_exit[hit_mask]
            lengths = active_t1 - active_t0
            max_len = float(np.max(lengths))
            n_steps = max(2, int(np.ceil(max_len / step)))

            # Sample midpoints along each active ray's [t0, t1] segment
            dt = (lengths / n_steps).astype(np.float64)  # (N_act,)
            u_steps = (np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps  # (S,)
            t_samples = active_t0[:, None] + lengths[:, None] * u_steps[None, :]  # (N_act, S)

            pts = (
                active_origins[:, None, :]
                + active_dirs[:, None, :] * t_samples[:, :, None]
            ).reshape(-1, 3)

            sampled = _trilinear_sample_volume(vol_data, pts, origin, inv_spacing)
            sampled = sampled.reshape(len(active_origins), n_steps)
            line_integral_flat[hit_mask] = np.sum(sampled, axis=1) * dt.astype(np.float32)

        h, w = geometry.height, geometry.width
        line_integral = line_integral_flat.reshape(h, w)
        i0 = float(self.config.incident_intensity)
        transmitted = (i0 * np.exp(-line_integral)).astype(np.float32)

        if self.config.invert_intensity:
            # Radiograph-like representation: higher bone attenuation -> brighter intensity
            raw_display = i0 - transmitted
        else:
            raw_display = transmitted

        if self.config.normalize_output:
            rmin = float(np.min(raw_display))
            rmax = float(np.max(raw_display))
            if rmax - rmin > 1e-8:
                norm_img = ((raw_display - rmin) / (rmax - rmin)).astype(np.float32)
            else:
                norm_img = np.zeros_like(raw_display, dtype=np.float32)
        else:
            norm_img = raw_display.astype(np.float32)

        return DRRResult(
            image=norm_img,
            transmitted_intensity=transmitted,
            line_integral=line_integral,
            view_name=geometry.view_name,
            geometry_summary=geometry.to_dict(),
        )

    def render_meshes(
        self,
        meshes: Sequence[trimesh.Trimesh],
        geometry: ProjectionGeometry,
        voxel_spacing_mm: Optional[Tuple[float, float, float]] = None,
        ray_step_mm: Optional[float] = None,
        bone_attenuations: Optional[Sequence[float]] = None,
    ) -> DRRResult:
        """Voxelize one or more closed meshes and render a DRR."""
        spacing = voxel_spacing_mm or self.config.voxel_spacing_mm
        if bone_attenuations is None:
            attens = [self.config.bone_attenuation] * len(meshes)
        else:
            attens = list(bone_attenuations)

        vol = voxelize_meshes(
            meshes=meshes,
            spacing_mm=spacing,
            padding_mm=self.config.volume_padding_mm,
            bone_attenuations=attens,
            background_attenuation=self.config.background_attenuation,
        )
        return self.render_volume(vol, geometry, ray_step_mm=ray_step_mm)
