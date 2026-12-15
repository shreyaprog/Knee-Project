"""Render read-only degenerate-surface diagnostics for representative subjects."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "outputs/reports/anatomical_ssm"
DATA = ROOT / "data/processed/anatomical_variation"
OUT = ROOT / "outputs/visualizations/anatomical_ssm/degenerate"


def as_poly(vertices: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    faces_pv = np.column_stack((np.full(len(faces), 3, dtype=np.int64), faces)).ravel()
    return pv.PolyData(vertices, faces_pv)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for bone in ("femur", "tibia"):
        summary_dir = REPORT / "degenerate_subjects" / bone
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in summary_dir.glob("*.json")]
        reports.sort(key=lambda x: x["exact_zero_area_triangle_count"])
        chosen = [reports[len(reports)//2], reports[-1]]
        with np.load(DATA / f"{bone}_registered_shapes.npz", allow_pickle=False) as d:
            ids = [str(x) for x in d["subject_ids"]]
            node_ids = d["surface_node_ids"]
            coords_all = d["coordinates_all_nodes"]
            sidx = d["surface_node_indices"]
            faces = d["faces"]
            elem_ids = d["element_ids"]
        for report in chosen:
            sid = report["subject_id"]
            si = ids.index(sid)
            vertices = coords_all[si, sidx]
            tri = vertices[faces]
            areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)*0.5
            zero_idx = np.flatnonzero(areas == 0)
            duplicate_groups = report["duplicate_coordinate_groups_original_node_ids"]
            duplicate_ids = {n for group in duplicate_groups for n in group}
            duplicate_points = vertices[np.isin(node_ids, list(duplicate_ids))]
            # Apply the documented lowest-original-ID representative map, then
            # show the surface left after collapsed/repeated faces are removed.
            id_index = {int(n): i for i, n in enumerate(node_ids)}
            remapped = faces.copy()
            for group in duplicate_groups:
                rep = min(group)
                rep_i = id_index[rep]
                members = [id_index[n] for n in group]
                for member in members:
                    remapped[remapped == member] = rep_i
            collapsed = ((remapped[:, 0] == remapped[:, 1]) | (remapped[:, 1] == remapped[:, 2]) | (remapped[:, 2] == remapped[:, 0]))
            canonical = np.sort(remapped, axis=1)
            _, inv, counts = np.unique(canonical, axis=0, return_inverse=True, return_counts=True)
            duplicate_face = counts[inv] > 1
            removed = collapsed | duplicate_face
            kept_faces = remapped[~removed]
            unique_used = np.unique(kept_faces)
            compact = np.searchsorted(unique_used, kept_faces)
            corrected = as_poly(vertices[unique_used], compact)

            pl = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1500, 750))
            pl.set_background("white")
            pl.subplot(0, 0)
            pl.add_mesh(as_poly(vertices, faces), color="#a8b0b8", opacity=0.8, show_edges=False)
            if len(duplicate_points):
                pl.add_points(duplicate_points, color="#f6ad55", point_size=3, render_points_as_spheres=True)
            if len(zero_idx):
                deg_poly = as_poly(vertices, faces[zero_idx])
                pl.add_mesh(deg_poly, color="#e53e3e", opacity=0.95, show_edges=True, line_width=1)
                centers = tri[zero_idx].mean(axis=1)
                pl.add_points(centers, color="#c53030", point_size=4, render_points_as_spheres=True)
            pl.add_text(f"{bone.title()} {sid}: original\nred = zero-area facets; orange = duplicated node positions", font_size=10, color="black")
            pl.subplot(0, 1)
            pl.add_mesh(corrected, color="#68a691", opacity=0.9, show_edges=False)
            if np.any(removed):
                affected_centers = tri[removed].mean(axis=1)
                pl.add_points(affected_centers, color="#805ad5", point_size=3, render_points_as_spheres=True)
            pl.add_text(f"Coordinate-dedup simulation\nremoved/collapsed facets: {int(np.count_nonzero(removed))}; original IDs retained in report", font_size=10, color="black")
            pl.view_isometric()
            pl.link_views()
            path = OUT / f"{bone}_{sid}_duplicate_geometry.png"
            pl.screenshot(str(path))
            pl.close()
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
