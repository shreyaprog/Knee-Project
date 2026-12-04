"""3D mesh loading, cleaning, geometric alignment, transformations, and voxelization.

Coordinate Convention (Right-Handed Anatomical Frame, mm):
    +X : Lateral (right) / -X : Medial (left)
    +Y : Anterior / -Y : Posterior
    +Z : Superior (proximal) / -Z : Inferior (distal)

Transformation Order:
    p_world = R @ (scale * p_local) + translation
    where R is constructed from Euler angles using ``scipy.spatial.transform.Rotation``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyvista as pv
import trimesh
import vtk
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from vtkmodules.util import numpy_support

logger = logging.getLogger(__name__)

SUPPORTED_MESH_EXTENSIONS = {".stl", ".ply", ".obj"}


def _try_import_simpleitk() -> Any:
    try:
        import SimpleITK as sitk  # type: ignore

        return sitk
    except ImportError:
        return None


@dataclass
class MeshValidationReport:
    """Summary of geometric validation checks for a 3D surface mesh."""

    num_vertices: int
    num_faces: int
    has_non_finite: bool
    num_degenerate_faces: int
    is_watertight: bool
    is_winding_consistent: bool
    num_connected_components: int
    bounds_min: Tuple[float, float, float]
    bounds_max: Tuple[float, float, float]
    dimensions: Tuple[float, float, float]
    surface_area: float
    volume: Optional[float]
    is_valid: bool
    warnings: List[str]


@dataclass
class VoxelVolume:
    """3D voxelized scalar attenuation volume with spatial metadata.

    Note:
        ``bone_attenuation`` is a configurable synthetic linear attenuation value
        (in 1/mm) for forward DRR projection, NOT a measured clinical Hounsfield unit.
    """

    data: np.ndarray  # Shape (Nx, Ny, Nz), float32, indexed [ix, iy, iz]
    spacing_mm: Tuple[float, float, float]
    origin_mm: Tuple[float, float, float]
    bone_attenuation: float = 0.025
    background_attenuation: float = 0.0

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]), int(self.data.shape[2]))

    def world_to_index(self, points_mm: np.ndarray) -> np.ndarray:
        """Convert world coordinates (N, 3) in mm to continuous voxel indices (N, 3)."""
        origin = np.asarray(self.origin_mm, dtype=np.float64)
        spacing = np.asarray(self.spacing_mm, dtype=np.float64)
        return (np.asarray(points_mm, dtype=np.float64) - origin) / spacing

    def index_to_world(self, indices: np.ndarray) -> np.ndarray:
        """Convert voxel indices (N, 3) to world coordinates (N, 3) in mm."""
        origin = np.asarray(self.origin_mm, dtype=np.float64)
        spacing = np.asarray(self.spacing_mm, dtype=np.float64)
        return np.asarray(indices, dtype=np.float64) * spacing + origin

    def validate(self) -> Dict[str, Any]:
        """Validate voxel volume shape, finiteness, and foreground occupancy."""
        finite = bool(np.all(np.isfinite(self.data)))
        nonzero_voxels = int(np.sum(self.data > self.background_attenuation))
        total_voxels = int(self.data.size)
        return {
            "shape": self.shape,
            "spacing_mm": self.spacing_mm,
            "origin_mm": self.origin_mm,
            "is_finite": finite,
            "nonzero_voxels": nonzero_voxels,
            "occupancy_fraction": float(nonzero_voxels / max(total_voxels, 1)),
            "min_value": float(np.min(self.data)),
            "max_value": float(np.max(self.data)),
        }

    def to_simpleitk(self) -> Any:
        """Convert to a SimpleITK Image (preserving spacing and origin)."""
        sitk = _try_import_simpleitk()
        if sitk is None:
            raise ImportError("SimpleITK is not installed. Install SimpleITK to export SITK images.")
        # SimpleITK expects array ordered (Z, Y, X) for GetImageFromArray
        arr_zyx = np.transpose(self.data, (2, 1, 0)).copy()
        img = sitk.GetImageFromArray(arr_zyx)
        img.SetSpacing(tuple(float(s) for s in self.spacing_mm))
        img.SetOrigin(tuple(float(o) for o in self.origin_mm))
        return img

    @classmethod
    def from_simpleitk(cls, img: Any, bone_attenuation: float = 0.025) -> "VoxelVolume":
        """Create a VoxelVolume from a SimpleITK Image."""
        sitk = _try_import_simpleitk()
        if sitk is None:
            raise ImportError("SimpleITK is not installed.")
        arr_zyx = sitk.GetArrayFromImage(img)
        arr_xyz = np.transpose(arr_zyx, (2, 1, 0)).astype(np.float32)
        spacing = tuple(float(s) for s in img.GetSpacing())
        origin = tuple(float(o) for o in img.GetOrigin())
        return cls(
            data=arr_xyz,
            spacing_mm=(spacing[0], spacing[1], spacing[2]),
            origin_mm=(origin[0], origin[1], origin[2]),
            bone_attenuation=bone_attenuation,
        )


def trimesh_to_pyvista(mesh: trimesh.Trimesh) -> pv.PolyData:
    """Convert a ``trimesh.Trimesh`` to a ``pyvista.PolyData`` surface mesh."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return pv.PolyData(verts)
    n_faces = faces.shape[0]
    pv_faces = np.hstack([np.full((n_faces, 1), 3, dtype=np.int64), faces]).ravel()
    poly = pv.PolyData(verts, pv_faces)
    return poly


def pyvista_to_trimesh(poly: pv.PolyData) -> trimesh.Trimesh:
    """Convert a triangulated ``pyvista.PolyData`` to a ``trimesh.Trimesh``."""
    tri = poly.triangulate() if not poly.is_all_triangles else poly
    verts = np.asarray(tri.points, dtype=np.float64)
    faces_arr = np.asarray(tri.faces, dtype=np.int64)
    if faces_arr.size == 0:
        return trimesh.Trimesh(vertices=verts, faces=np.zeros((0, 3), dtype=np.int64), process=False)
    faces = faces_arr.reshape(-1, 4)[:, 1:4]
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def load_mesh(path: Path | str, clean: bool = True) -> trimesh.Trimesh:
    """Load an STL, PLY, or OBJ mesh file into a ``trimesh.Trimesh``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Mesh file not found: {p}")
    if p.suffix.lower() not in SUPPORTED_MESH_EXTENSIONS:
        raise ValueError(
            f"Unsupported mesh format '{p.suffix}'. Supported: {sorted(SUPPORTED_MESH_EXTENSIONS)}"
        )

    loaded = trimesh.load(str(p), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"Mesh scene '{p}' contains no geometry.")
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))

    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Loaded object from '{p}' is not a Trimesh: {type(loaded)}")

    mesh = loaded.copy()
    if clean:
        mesh = clean_mesh(mesh)
    return mesh


def save_mesh(mesh: trimesh.Trimesh, path: Path | str) -> Path:
    """Export a ``trimesh.Trimesh`` to STL, PLY, or OBJ."""
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED_MESH_EXTENSIONS:
        raise ValueError(
            f"Unsupported export format '{p.suffix}'. Supported: {sorted(SUPPORTED_MESH_EXTENSIONS)}"
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(p))
    logger.debug("Saved mesh (%d vertices, %d faces) to %s", len(mesh.vertices), len(mesh.faces), p)
    return p


def clean_mesh(
    mesh: trimesh.Trimesh,
    keep_largest_component: bool = True,
    fix_normals: bool = True,
    merge_tolerance: float = 1e-8,
) -> trimesh.Trimesh:
    """Remove duplicate vertices, degenerate faces, isolated components, and fix normals."""
    m = mesh.copy()

    # Remove non-finite vertices if any
    if not np.all(np.isfinite(m.vertices)):
        raise ValueError("Mesh contains non-finite (NaN or Inf) vertex coordinates.")

    # Remove duplicate vertices and degenerate faces
    m.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=int(max(1, -np.log10(max(merge_tolerance, 1e-12)))))
    m.update_faces(m.nondegenerate_faces(height=1e-10))
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()

    if keep_largest_component and len(m.faces) > 0:
        components = m.split(only_watertight=False)
        if len(components) > 1:
            components.sort(key=lambda c: len(c.faces), reverse=True)
            logger.debug(
                "Mesh had %d disconnected components; keeping largest (%d faces).",
                len(components),
                len(components[0].faces),
            )
            m = components[0]

    if fix_normals and len(m.faces) > 0:
        trimesh.repair.fix_inversion(m)
        trimesh.repair.fix_normals(m)

    return m


def validate_mesh(mesh: trimesh.Trimesh) -> MeshValidationReport:
    """Validate vertex/face counts, finiteness, normals, components, area, and volume."""
    warnings: List[str] = []
    n_verts = int(len(mesh.vertices))
    n_faces = int(len(mesh.faces))
    has_non_finite = not bool(np.all(np.isfinite(mesh.vertices)))

    if n_verts == 0 or n_faces == 0:
        return MeshValidationReport(
            num_vertices=n_verts,
            num_faces=n_faces,
            has_non_finite=has_non_finite,
            num_degenerate_faces=0,
            is_watertight=False,
            is_winding_consistent=False,
            num_connected_components=0,
            bounds_min=(0.0, 0.0, 0.0),
            bounds_max=(0.0, 0.0, 0.0),
            dimensions=(0.0, 0.0, 0.0),
            surface_area=0.0,
            volume=None,
            is_valid=False,
            warnings=["Mesh has zero vertices or faces."],
        )

    nondeg_mask = mesh.nondegenerate_faces(height=1e-10)
    num_deg = int(np.sum(~nondeg_mask))
    if num_deg > 0:
        warnings.append(f"Mesh contains {num_deg} degenerate faces.")

    components = mesh.split(only_watertight=False)
    n_comp = len(components)
    if n_comp > 1:
        warnings.append(f"Mesh has {n_comp} disconnected components.")

    is_wt = bool(mesh.is_watertight)
    is_winding = bool(mesh.is_winding_consistent)
    if not is_wt:
        warnings.append("Mesh is not watertight; volume measurement may be unreliable.")

    bounds = mesh.bounds
    bmin = tuple(float(x) for x in bounds[0])
    bmax = tuple(float(x) for x in bounds[1])
    dims = tuple(float(bmax[i] - bmin[i]) for i in range(3))

    area = float(mesh.area)
    vol: Optional[float] = None
    if is_wt:
        vol = float(abs(mesh.volume))

    is_valid = (not has_non_finite) and n_verts >= 4 and n_faces >= 4 and area > 0.0
    return MeshValidationReport(
        num_vertices=n_verts,
        num_faces=n_faces,
        has_non_finite=has_non_finite,
        num_degenerate_faces=num_deg,
        is_watertight=is_wt,
        is_winding_consistent=is_winding,
        num_connected_components=n_comp,
        bounds_min=(bmin[0], bmin[1], bmin[2]),
        bounds_max=(bmax[0], bmax[1], bmax[2]),
        dimensions=(dims[0], dims[1], dims[2]),
        surface_area=area,
        volume=vol,
        is_valid=is_valid,
        warnings=warnings,
    )


def compute_bounding_box(mesh: trimesh.Trimesh) -> Dict[str, np.ndarray]:
    """Return min, max, center, and extents of the axis-aligned bounding box."""
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    return {
        "min": bounds[0],
        "max": bounds[1],
        "center": 0.5 * (bounds[0] + bounds[1]),
        "extents": bounds[1] - bounds[0],
    }


def compute_normals(mesh: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray]:
    """Return (vertex_normals, face_normals) arrays."""
    return np.asarray(mesh.vertex_normals, dtype=np.float64), np.asarray(mesh.face_normals, dtype=np.float64)


def center_mesh(mesh: trimesh.Trimesh, method: str = "centroid") -> Tuple[trimesh.Trimesh, np.ndarray]:
    """Center a mesh at the origin and return (centered_mesh, shift_applied)."""
    m = mesh.copy()
    if method == "bbox":
        center = 0.5 * (m.bounds[0] + m.bounds[1])
    elif method == "centroid":
        center = np.mean(m.vertices, axis=0)
    else:
        raise ValueError(f"Unknown centering method '{method}'. Use 'centroid' or 'bbox'.")
    m.vertices = m.vertices - center
    return m, -center


def scale_mesh(
    mesh: trimesh.Trimesh,
    scale: float | Sequence[float],
    about_center: bool = True,
) -> trimesh.Trimesh:
    """Scale a mesh uniformly or anisotropically along (X, Y, Z)."""
    m = mesh.copy()
    scale_arr = np.asarray(scale, dtype=np.float64)
    if scale_arr.ndim == 0:
        scale_vec = np.full(3, float(scale_arr), dtype=np.float64)
    else:
        if scale_arr.shape != (3,):
            raise ValueError(f"Scale must be scalar or 3-element vector, got {scale_arr.shape}.")
        scale_vec = scale_arr

    if about_center:
        centroid = np.mean(m.vertices, axis=0)
        m.vertices = (m.vertices - centroid) * scale_vec + centroid
    else:
        m.vertices = m.vertices * scale_vec

    if np.prod(scale_vec) < 0:
        m.invert()
    return m


def build_rigid_transform(
    translation_mm: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    euler_order: str = "xyz",
) -> np.ndarray:
    """Construct a 4x4 homogeneous rigid transformation matrix.

    Transform order: ``p_out = R @ p_in + t``, where ``R`` is created from
    Euler angles ``rotation_deg`` in degrees using ``euler_order``.
    """
    t = np.asarray(translation_mm, dtype=np.float64)
    r_deg = np.asarray(rotation_deg, dtype=np.float64)
    if t.shape != (3,) or r_deg.shape != (3,):
        raise ValueError("translation_mm and rotation_deg must be 3-element sequences.")
    rot = Rotation.from_euler(euler_order, r_deg, degrees=True).as_matrix()
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = t
    return mat


def apply_transform_matrix(mesh: trimesh.Trimesh, matrix_4x4: np.ndarray) -> trimesh.Trimesh:
    """Apply a 4x4 homogeneous transformation matrix to a mesh."""
    mat = np.asarray(matrix_4x4, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) transform matrix, got {mat.shape}.")
    m = mesh.copy()
    m.apply_transform(mat)
    return m


def transform_mesh(
    mesh: trimesh.Trimesh,
    translation_mm: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    scale: float | Sequence[float] = 1.0,
    euler_order: str = "xyz",
    about_origin: bool = False,
) -> trimesh.Trimesh:
    """Apply scale -> rotation -> translation to a mesh.

    When ``about_origin`` is False, rotation and scaling occur around the mesh
    centroid before applying ``translation_mm`` so pose rotations stay intuitive.
    """
    m = mesh.copy()
    centroid = np.zeros(3, dtype=np.float64) if about_origin else np.mean(m.vertices, axis=0)
    verts = m.vertices - centroid

    scale_arr = np.asarray(scale, dtype=np.float64)
    if scale_arr.ndim == 0:
        verts = verts * float(scale_arr)
    else:
        verts = verts * scale_arr.reshape(1, 3)

    rot = Rotation.from_euler(euler_order, np.asarray(rotation_deg, dtype=np.float64), degrees=True).as_matrix()
    t = np.asarray(translation_mm, dtype=np.float64)
    m.vertices = (verts @ rot.T) + centroid + t
    return m


def compute_rigid_alignment_kabsch(
    source_points: np.ndarray,
    target_points: np.ndarray,
    allow_scaling: bool = False,
) -> Tuple[np.ndarray, float]:
    """Compute optimal rigid (or similarity) transformation aligning source to target.

    Solves ``min_{s, R, t} || s * R @ source_i + t - target_i ||^2``.
    Returns (4x4 transform matrix, scale_factor).
    """
    src = np.asarray(source_points, dtype=np.float64)
    tgt = np.asarray(target_points, dtype=np.float64)
    if src.shape != tgt.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) point arrays, got {src.shape} and {tgt.shape}.")
    if len(src) < 3:
        raise ValueError("At least 3 corresponding points are required for 3D rigid alignment.")

    src_mean = src.mean(axis=0)
    tgt_mean = tgt.mean(axis=0)
    src_c = src - src_mean
    tgt_c = tgt - tgt_mean

    cov = (tgt_c.T @ src_c) / float(len(src))
    u, s_vals, vt = np.linalg.svd(cov)
    d = np.linalg.det(u @ vt)
    s_diag = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    rot = u @ s_diag @ vt

    if allow_scaling:
        var_src = np.mean(np.sum(src_c ** 2, axis=1))
        scale = float(np.sum(s_vals * np.diag(s_diag)) / max(var_src, 1e-12))
    else:
        scale = 1.0

    t = tgt_mean - scale * (rot @ src_mean)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = scale * rot
    mat[:3, 3] = t
    return mat, scale


def align_by_landmarks(
    source_mesh: trimesh.Trimesh,
    source_landmarks: np.ndarray,
    target_landmarks: np.ndarray,
    allow_scaling: bool = False,
) -> Tuple[trimesh.Trimesh, np.ndarray]:
    """Align a source mesh to a target using corresponding anatomical landmarks."""
    mat, _ = compute_rigid_alignment_kabsch(
        source_landmarks, target_landmarks, allow_scaling=allow_scaling
    )
    return apply_transform_matrix(source_mesh, mat), mat


def icp_align(
    source_points: np.ndarray,
    target_points: np.ndarray,
    max_iterations: int = 50,
    tolerance: float = 1e-5,
    allow_scaling: bool = False,
    init_centroid_align: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Geometric Iterative Closest Point (ICP) alignment of source points to target points.

    Note:
        ICP performs purely geometric nearest-neighbor alignment and does NOT
        guarantee true anatomical correspondence on its own.
    """
    src = np.asarray(source_points, dtype=np.float64).copy()
    tgt = np.asarray(target_points, dtype=np.float64)

    total_mat = np.eye(4, dtype=np.float64)
    if init_centroid_align:
        shift = tgt.mean(axis=0) - src.mean(axis=0)
        src = src + shift
        total_mat[:3, 3] = shift

    tree = cKDTree(tgt)
    prev_err = np.inf
    history: List[float] = []

    for it in range(max_iterations):
        dists, indices = tree.query(src, k=1)
        mean_err = float(np.mean(dists))
        history.append(mean_err)

        step_mat, _ = compute_rigid_alignment_kabsch(
            src, tgt[indices], allow_scaling=allow_scaling
        )
        src = (src @ step_mat[:3, :3].T) + step_mat[:3, 3]
        total_mat = step_mat @ total_mat

        if abs(prev_err - mean_err) < tolerance:
            break
        prev_err = mean_err

    final_dists, _ = tree.query(src, k=1)
    info = {
        "iterations": len(history),
        "final_mean_distance": float(np.mean(final_dists)),
        "final_rmse": float(np.sqrt(np.mean(final_dists ** 2))),
        "error_history": history,
    }
    return src, total_mat, info


def compute_combined_voxel_grid(
    meshes: Sequence[trimesh.Trimesh],
    spacing_mm: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    padding_mm: float = 12.0,
) -> Tuple[Tuple[float, float, float], Tuple[int, int, int]]:
    """Compute a shared voxel grid (origin_mm, dimensions) enclosing all meshes."""
    if not meshes:
        raise ValueError("At least one mesh is required to compute a voxel grid.")
    bmins = np.vstack([m.bounds[0] for m in meshes])
    bmaxs = np.vstack([m.bounds[1] for m in meshes])
    gmin = np.min(bmins, axis=0) - float(padding_mm)
    gmax = np.max(bmaxs, axis=0) + float(padding_mm)
    spacing = np.asarray(spacing_mm, dtype=np.float64)
    dims = np.maximum(np.ceil((gmax - gmin) / spacing).astype(int) + 1, 4)
    return (float(gmin[0]), float(gmin[1]), float(gmin[2])), (int(dims[0]), int(dims[1]), int(dims[2]))


def _vtk_voxelize_single_mesh(
    mesh: trimesh.Trimesh,
    origin_mm: Tuple[float, float, float],
    spacing_mm: Tuple[float, float, float],
    dims: Tuple[int, int, int],
) -> np.ndarray:
    """Fast C++ VTK scanline surface-to-binary-volume rasterization."""
    poly = trimesh_to_pyvista(mesh)
    white_image = vtk.vtkImageData()
    white_image.SetSpacing(*spacing_mm)
    white_image.SetDimensions(*dims)
    white_image.SetExtent(0, dims[0] - 1, 0, dims[1] - 1, 0, dims[2] - 1)
    white_image.SetOrigin(*origin_mm)
    white_image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    white_image.GetPointData().GetScalars().Fill(1)

    pol2stenc = vtk.vtkPolyDataToImageStencil()
    pol2stenc.SetInputData(poly)
    pol2stenc.SetOutputOrigin(*origin_mm)
    pol2stenc.SetOutputSpacing(*spacing_mm)
    pol2stenc.SetOutputWholeExtent(white_image.GetExtent())
    pol2stenc.Update()

    imgstenc = vtk.vtkImageStencil()
    imgstenc.SetInputData(white_image)
    imgstenc.SetStencilConnection(pol2stenc.GetOutputPort())
    imgstenc.ReverseStencilOff()
    imgstenc.SetBackgroundValue(0)
    imgstenc.Update()

    vtk_out = imgstenc.GetOutput()
    flat = numpy_support.vtk_to_numpy(vtk_out.GetPointData().GetScalars())
    # VTK stores image scalars in Fortran order (x varies fastest, then y, then z)
    arr_xyz = flat.reshape(dims[2], dims[1], dims[0]).transpose(2, 1, 0)
    return arr_xyz > 0


def voxelize_mesh(
    mesh: trimesh.Trimesh,
    spacing_mm: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    padding_mm: float = 12.0,
    origin_mm: Optional[Tuple[float, float, float]] = None,
    dims: Optional[Tuple[int, int, int]] = None,
    bone_attenuation: float = 0.025,
    background_attenuation: float = 0.0,
) -> VoxelVolume:
    """Voxelize a closed surface mesh into a 3D attenuation volume."""
    return voxelize_meshes(
        meshes=[mesh],
        spacing_mm=spacing_mm,
        padding_mm=padding_mm,
        origin_mm=origin_mm,
        dims=dims,
        bone_attenuations=[bone_attenuation],
        background_attenuation=background_attenuation,
    )


def voxelize_meshes(
    meshes: Sequence[trimesh.Trimesh],
    spacing_mm: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    padding_mm: float = 12.0,
    origin_mm: Optional[Tuple[float, float, float]] = None,
    dims: Optional[Tuple[int, int, int]] = None,
    bone_attenuations: Optional[Sequence[float]] = None,
    background_attenuation: float = 0.0,
) -> VoxelVolume:
    """Voxelize one or more closed meshes onto a shared 3D voxel grid."""
    if not meshes:
        raise ValueError("At least one mesh must be supplied to voxelize_meshes.")

    if origin_mm is None or dims is None:
        auto_origin, auto_dims = compute_combined_voxel_grid(
            meshes, spacing_mm=spacing_mm, padding_mm=padding_mm
        )
        origin_mm = origin_mm or auto_origin
        dims = dims or auto_dims

    if bone_attenuations is None:
        attens = [0.025] * len(meshes)
    else:
        if len(bone_attenuations) != len(meshes):
            raise ValueError("bone_attenuations length must match meshes length.")
        attens = [float(a) for a in bone_attenuations]

    vol = np.full(dims, float(background_attenuation), dtype=np.float32)
    for mesh, mu in zip(meshes, attens):
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue
        mask = _vtk_voxelize_single_mesh(mesh, origin_mm=origin_mm, spacing_mm=spacing_mm, dims=dims)
        vol[mask] = float(mu)

    return VoxelVolume(
        data=vol,
        spacing_mm=(float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])),
        origin_mm=(float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2])),
        bone_attenuation=float(max(attens)),
        background_attenuation=float(background_attenuation),
    )
