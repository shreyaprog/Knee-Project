"""Read-only diagnosis and correction simulations for DU registered surfaces."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "outputs/reports/anatomical_ssm"
SUBREPORT = REPORT / "degenerate_subjects"
DATA = ROOT / "data/processed/anatomical_variation"
STL = ROOT / "data/raw/anatomical_variation/registered models/STL"
VIZ = ROOT / "outputs/visualizations/anatomical_ssm/degenerate"
COORD_DECIMALS = 4  # observed source INP precision, verified from raw text records


def mesh_topology(faces: np.ndarray, n_vertices: int) -> dict:
    """Return components and edge incidence diagnostics without altering faces."""
    if len(faces) == 0:
        return {"face_connected_components": 0, "isolated_vertices": int(n_vertices), "boundary_edges": 0, "nonmanifold_edges": 0}
    edge_pairs = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    edge_pairs.sort(axis=1)
    unique_edges, edge_counts = np.unique(edge_pairs, axis=0, return_counts=True)
    used = np.unique(unique_edges)
    compact_edges = np.searchsorted(used, unique_edges)
    graph = coo_matrix((np.ones(2 * len(unique_edges)),
                        (np.r_[compact_edges[:, 0], compact_edges[:, 1]], np.r_[compact_edges[:, 1], compact_edges[:, 0]])),
                       shape=(len(used), len(used))).tocsr()
    n_comp, _ = connected_components(graph, directed=False, return_labels=True)
    return {"face_connected_components": int(n_comp), "isolated_vertices": int(n_vertices-len(used)), "boundary_edges": int(np.count_nonzero(edge_counts == 1)),
            "nonmanifold_edges": int(np.count_nonzero(edge_counts > 2))}


def triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    return np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5


def group_rows(ids: np.ndarray, inverse: np.ndarray, counts: np.ndarray) -> list[list[int]]:
    rows = []
    order = np.argsort(inverse)
    sorted_inverse = inverse[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_inverse)) + 1]
    ends = np.r_[starts[1:], len(order)]
    for start, end in zip(starts, ends):
        if end - start > 1:
            rows.append(sorted(int(x) for x in ids[order[start:end]]))
    return rows


def exact_group_map(ids: np.ndarray, inv: np.ndarray, counts: np.ndarray) -> dict[int, int]:
    # Canonical original ID per exact coordinate group: lowest ID; IDs remain in source reports.
    out = {}
    order = np.argsort(inv)
    sorted_inv = inv[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_inv)) + 1]
    ends = np.r_[starts[1:], len(order)]
    for start, end in zip(starts, ends):
        if end - start > 1:
            members = ids[order[start:end]]
            rep = int(members.min())
            out.update({int(x): rep for x in members})
    return out


def stl_diagnostics(bone: str, sid: str, inp_vertices: np.ndarray, inp_faces: np.ndarray) -> dict:
    structure = "distfemur" if bone == "femur" else "proxtibia"
    path = STL / f"{sid}_{structure}_registered.stl"
    mesh = trimesh.load(path, force="mesh", process=False)
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) * 0.5
    return {"file": str(path.relative_to(ROOT)), "vertices_as_loaded": len(mesh.vertices), "faces": len(mesh.faces),
            "zero_area_facets": int(np.count_nonzero(areas == 0)),
            "positive_area_min": float(areas[areas > 0].min()) if np.any(areas > 0) else None,
            "positive_area_median": float(np.median(areas[areas > 0])) if np.any(areas > 0) else None,
            "bounds": np.asarray(mesh.bounds).tolist(),
            "inp_triangle_count": int(len(inp_faces)),
            "note": "STL stores triangle facets without the INP node-ID graph; facets were checked geometrically, not treated as indexed correspondence."}


def analyze_bone(bone: str) -> dict:
    path = DATA / f"{bone}_registered_shapes.npz"
    with np.load(path, allow_pickle=False) as d:
        subjects = [str(x) for x in d["subject_ids"]]
        all_coords = d["coordinates_all_nodes"]
        node_ids = d["node_ids"]
        sidx = d["surface_node_indices"]
        sids = d["surface_node_ids"]
        elem_ids = d["element_ids"]
        elem_node_ids = d["element_node_ids"]
        unused_ids = d["unused_node_ids"]
        unused_xyz_all = d["unused_node_coordinates"]
        faces = d["faces"]
    shape_reports = []
    exact_signatures: list[set[tuple[int, ...]]] = []
    degenerate_sets: list[set[int]] = []
    areas_by_subject: list[np.ndarray] = []
    maps: list[dict[int, int]] = []
    duplicate_group_freq: Counter[tuple[int, ...]] = Counter()
    zero_elem_freq: Counter[int] = Counter()
    surface_faces = faces.copy()
    for si, sid in enumerate(subjects):
        xyz = all_coords[si, sidx]
        unused_xyz = unused_xyz_all[si]
        unique_xyz, inv, counts = np.unique(xyz, axis=0, return_inverse=True, return_counts=True)
        dup_groups = group_rows(sids, inv, counts)
        signatures = {tuple(g) for g in dup_groups}
        exact_signatures.append(signatures)
        duplicate_group_freq.update(signatures)
        duplicate_nodes = {x for g in dup_groups for x in g}
        dup_node_mask = np.isin(sids, list(duplicate_nodes)) if duplicate_nodes else np.zeros(len(sids), bool)
        dup_coordinate_positions = unique_xyz[counts > 1]

        # Coordinate proximity below source decimal resolution is descriptive only.
        tree = cKDTree(xyz)
        pairs_1e4 = tree.query_pairs(r=10 ** (-COORD_DECIMALS), output_type="ndarray")
        pairs_1e3 = tree.query_pairs(r=10 ** (1 - COORD_DECIMALS), output_type="ndarray")
        if len(pairs_1e4):
            pairs_1e4 = pairs_1e4[np.linalg.norm(xyz[pairs_1e4[:, 0]] - xyz[pairs_1e4[:, 1]], axis=1) > 0]
        if len(pairs_1e3):
            pairs_1e3 = pairs_1e3[np.linalg.norm(xyz[pairs_1e3[:, 0]] - xyz[pairs_1e3[:, 1]], axis=1) > 0]
        pair_1e4_ids = [[int(sids[a]), int(sids[b])] for a, b in pairs_1e4]

        areas = triangle_areas(xyz, surface_faces)
        exact_zero = areas == 0.0
        positive = areas[~exact_zero]
        med_pos = float(np.median(positive)) if len(positive) else 0.0
        bounds = np.asarray(xyz).min(axis=0), np.asarray(xyz).max(axis=0)
        extent = float(np.linalg.norm(bounds[1] - bounds[0]))
        # First-order area uncertainty bound implied by 4-decimal coordinate rounding.
        # Each endpoint coordinate has rounding error <= half one printed increment.
        eps_vec = np.sqrt(3.0) * (0.5 * 10 ** (-COORD_DECIMALS))
        tri = xyz[surface_faces]
        e1 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
        e2 = np.linalg.norm(tri[:, 2] - tri[:, 0], axis=1)
        area_rounding_bound = 0.5 * ((2 * eps_vec) * e1 + e2 * (2 * eps_vec) + (2 * eps_vec) ** 2)
        small_bins = {f"area_le_{x:g}_of_positive_median": int(np.count_nonzero((areas > 0) & (areas <= med_pos*x)))
                      for x in (1e-8, 1e-6, 1e-4)}
        zero_ids = set(int(x) for x in elem_ids[exact_zero])
        degenerate_sets.append(zero_ids)
        zero_elem_freq.update(zero_ids)
        areas_by_subject.append(areas)
        maps.append(exact_group_map(sids, inv, counts))

        # Elements causing exact degeneracy with original node IDs and coincident groups.
        zero_rows = np.flatnonzero(exact_zero)
        node_to_group = {node: g for g in dup_groups for node in g}
        zero_records = []
        for ei in zero_rows:
            ids = [int(x) for x in elem_node_ids[ei]]
            caused_by = []
            hit_groups = {tuple(node_to_group[n]) for n in ids if n in node_to_group}
            for g in hit_groups:
                if len(set(ids).intersection(g)) > 1:
                    caused_by.append(list(g))
            zero_records.append({"element_id": int(elem_ids[ei]), "node_ids": ids,
                                "coincident_node_groups": caused_by})
        dup_elements_same_group = 0
        for erow in elem_node_ids:
            row = list(map(int, erow))
            signatures = {tuple(node_to_group[n]) for n in row if n in node_to_group}
            if any(sum(n in g for n in row) > 1 for g in signatures):
                dup_elements_same_group += 1

        # A: deterministic representative mapping, then duplicate face removal simulation.
        remap_by_node = exact_group_map(sids, inv, counts)
        id_to_surface_index = {int(nid): i for i, nid in enumerate(sids)}
        remap_indices = np.arange(len(sids), dtype=np.int64)
        for nid, representative in remap_by_node.items():
            remap_indices[id_to_surface_index[nid]] = id_to_surface_index[representative]
        remapped_faces = remap_indices[surface_faces]
        collapsed = ((remapped_faces[:, 0] == remapped_faces[:, 1]) |
                     (remapped_faces[:, 1] == remapped_faces[:, 2]) |
                     (remapped_faces[:, 2] == remapped_faces[:, 0]))
        # Canonical triangle identity ignores winding for duplicate-face simulation.
        canon = np.sort(remapped_faces, axis=1)
        _, face_inverse, face_counts = np.unique(canon, axis=0, return_inverse=True, return_counts=True)
        duplicate_face_indices = face_counts[face_inverse] > 1
        remove_a = collapsed | duplicate_face_indices
        keep_a = ~remove_a
        a_faces = remapped_faces[keep_a]
        # Reindex to compact post-merge vertex identifiers for component counts.
        used_a = np.unique(a_faces)
        _, a_inverse = np.unique(used_a, return_inverse=True)
        a_index = {int(old): int(new) for old, new in zip(used_a, a_inverse)}
        a_compact = np.asarray([[a_index[int(v)] for v in row] for row in a_faces], dtype=np.int64)
        a_top = mesh_topology(a_compact, len(used_a))

        inp_top = mesh_topology(surface_faces, len(sids))
        # Per-node incident element counts and duplicate groups whose members
        # have disjoint local triangle neighborhoods.
        incident = {int(nid): set() for nid in sids}
        for ei, row in enumerate(elem_node_ids):
            for nid in row:
                incident[int(nid)].add(int(elem_ids[ei]))
        disjoint_neighborhood_groups = 0
        for group in dup_groups:
            if len(group) >= 2 and all(incident[group[i]].isdisjoint(incident[group[j]])
                                       for i in range(len(group)) for j in range(i+1, len(group))):
                disjoint_neighborhood_groups += 1

        report = {
            "bone": bone, "subject_id": sid, "node_count": int(len(node_ids)),
            "surface_node_count": int(len(sids)), "unique_surface_coordinate_positions": int(len(unique_xyz)),
            "exact_duplicate_coordinate_group_count": int(len(dup_groups)),
            "surface_nodes_in_exact_duplicate_groups": int(len(duplicate_nodes)),
            "unused_node_count": int(len(unused_ids)),
            "unused_nodes_coincident_with_surface": int(np.count_nonzero(np.any(np.all(unused_xyz[:, None, :] == xyz[None, :, :], axis=2), axis=1))) if len(unused_xyz) else 0,
            "exact_duplicate_groups_among_unused_nodes": int(np.count_nonzero(np.unique(unused_xyz, axis=0, return_counts=True)[1] > 1)) if len(unused_xyz) else 0,
            "duplicate_group_size_distribution": dict(sorted(Counter(len(g) for g in dup_groups).items())),
            "duplicate_coordinate_groups_original_node_ids": dup_groups,
            "approximate_pairs_distance_le_1e-4": int(len(pairs_1e4)),
            "approximate_pairs_distance_le_1e-3": int(len(pairs_1e3)),
            "approximate_pairs_at_1e-4_node_ids": pair_1e4_ids,
            "exact_zero_area_triangle_count": int(len(zero_rows)),
            "exact_zero_area_element_ids": [int(elem_ids[i]) for i in zero_rows],
            "exact_zero_area_element_node_ids_and_causing_groups": zero_records,
            "fraction_exact_zero_area_elements": float(len(zero_rows) / len(elem_ids)),
            "positive_area_quantiles_native_units2": {str(q): float(np.quantile(positive, q)) for q in (0.001, 0.01, 0.05, 0.5)} if len(positive) else {},
            "positive_area_min_native_units2": float(positive.min()) if len(positive) else None,
            "positive_triangle_count_with_area_within_source_rounding_bound": int(np.count_nonzero((areas > 0) & (areas <= area_rounding_bound))),
            "source_rounding_bound_area_quantiles_native_units2": [float(np.quantile(area_rounding_bound, q)) for q in (.5, .95, .99, 1.0)],
            "small_nonzero_area_descriptive_bins": small_bins,
            "triangles_with_multiple_nodes_from_same_duplicate_group": int(dup_elements_same_group),
            "duplicate_groups_with_pairwise_disjoint_incident_element_neighborhoods": int(disjoint_neighborhood_groups),
            "original_topology": inp_top,
            "approach_A_coordinate_dedup_simulation": {
                "node_groups_merged": int(len(duplicate_nodes) - len(dup_groups)),
                "original_surface_nodes": int(len(sids)), "unique_positions_after_merge": int(len(unique_xyz)),
                "faces_collapsed_to_repeated_vertex": int(np.count_nonzero(collapsed)),
                "duplicate_faces_after_merge": int(np.count_nonzero(duplicate_face_indices)),
                "faces_removed_in_simulation": int(np.count_nonzero(remove_a)),
                "topology_after_collapsed_and_duplicate_faces_removed": a_top,
                "warning": "Simulation only; original IDs/connectivity untouched. Merge uses lowest original node ID as canonical target."
            },
        }
        shape_reports.append(report)
        outdir = SUBREPORT / bone
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / f"{sid}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Cross-subject consistency of coordinate duplicate groups and degenerate element IDs.
    common_groups = set.intersection(*exact_signatures) if exact_signatures else set()
    union_groups = set.union(*exact_signatures) if exact_signatures else set()
    common_zero = set.intersection(*degenerate_sets) if degenerate_sets else set()
    union_zero = set.union(*degenerate_sets) if degenerate_sets else set()

    # B: remove only element IDs degenerate in every one of the 102 subjects.
    common_mask = np.isin(elem_ids, np.fromiter(common_zero, dtype=np.int64)) if common_zero else np.zeros(len(elem_ids), bool)
    approach_b = []
    for si, sid in enumerate(subjects):
        xyz = all_coords[si, sidx]
        kept = surface_faces[~common_mask]
        top = mesh_topology(kept, len(sids))
        areas = areas_by_subject[si]
        approach_b.append({"subject_id": sid, "removed_common_elements": int(common_mask.sum()),
                           "remaining_elements": int((~common_mask).sum()), "remaining_exact_zero_area_elements": int(np.count_nonzero(areas[~common_mask] == 0)),
                           "surface_area_fraction_retained": float(areas[~common_mask].sum() / areas.sum()) if areas.sum() else 0.0,
                           "topology_after_removal": top})

    # STL facet check on median and most-degenerate subjects.
    counts = [r["exact_zero_area_triangle_count"] for r in shape_reports]
    picks = {subjects[int(np.argmin(counts))], subjects[int(np.argsort(counts)[len(counts)//2])], subjects[int(np.argmax(counts))]}
    stl_results = []
    for sid in sorted(picks):
        si = subjects.index(sid)
        stl_results.append(stl_diagnostics(bone, sid, all_coords[si, sidx], surface_faces))

    # Frequency table is explicit and inspectable, including groups seen in one case only.
    group_csv = REPORT / f"{bone}_duplicate_group_subject_frequency.csv"
    with group_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["original_node_ids_group", "subjects_with_exact_coincidence", "fraction_of_102_subjects"])
        for group, n in sorted(duplicate_group_freq.items(), key=lambda x: (-x[1], x[0])):
            w.writerow([" ".join(map(str, group)), n, n / len(subjects)])
    element_csv = REPORT / f"{bone}_degenerate_element_subject_frequency.csv"
    with element_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["element_id", "subjects_zero_area", "fraction_of_102_subjects"])
        for eid, n in sorted(zero_elem_freq.items(), key=lambda x: (-x[1], x[0])):
            w.writerow([eid, n, n / len(subjects)])

    return {
        "bone": bone, "subjects": len(subjects), "nodes_per_subject": int(len(node_ids)),
        "surface_nodes": int(len(sids)), "elements_per_subject": int(len(elem_ids)),
        "exact_duplicate_group_count_min_median_max": [min(len(x) for x in exact_signatures),
            int(np.median([len(x) for x in exact_signatures])), max(len(x) for x in exact_signatures)],
        "unique_exact_duplicate_groups_union": int(len(union_groups)), "groups_shared_by_all_102_subjects": int(len(common_groups)),
        "fraction_of_duplicate_groups_shared_by_all": float(len(common_groups) / len(union_groups)) if union_groups else 1.0,
        "duplicate_group_subject_frequency_csv": str(group_csv.relative_to(ROOT)),
        "exact_zero_triangle_count_min_median_max": [min(counts), int(np.median(counts)), max(counts)],
        "exact_zero_triangle_fraction_all_facets": float(sum(counts)/(len(counts)*len(elem_ids))),
        "unique_degenerate_element_ids_union": int(len(union_zero)),
        "element_ids_degenerate_in_all_102_subjects": int(len(common_zero)),
        "degenerate_element_subject_frequency_csv": str(element_csv.relative_to(ROOT)),
        "approach_B_common_element_mask": {
            "common_mask_element_count": int(common_mask.sum()),
            "common_mask_element_ids": sorted(common_zero),
            "per_subject": approach_b,
            "interpretation": "This removes only IDs exactly degenerate in every subject; it does not remove subject-specific degenerate elements."
        },
        "representative_stl_facet_checks": stl_results,
        "per_subject_report_directory": str(SUBREPORT.relative_to(ROOT) / bone),
        "coordinate_duplicate_definition": "Exact XYZ equality on parsed INP float64 values. Approximate pair reports use distances <= 1e-4 and <=1e-3 native coordinate units, described against four-decimal source text resolution; these are descriptive, not merge thresholds.",
        "area_numerical_definition": "Exact-zero uses float64 cross-product area == 0. Positive areas are additionally compared to a per-triangle first-order worst-case area perturbation bound implied by 4-decimal XYZ rounding; relative-to-median bins are descriptive only."
    }


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    summaries = {bone: analyze_bone(bone) for bone in ("femur", "tibia")}
    (REPORT / "degenerate_geometry_analysis.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps({b: {k: v for k, v in s.items() if k not in ("approach_B_common_element_mask", "representative_stl_facet_checks")} for b, s in summaries.items()}, indent=2))


if __name__ == "__main__":
    main()
