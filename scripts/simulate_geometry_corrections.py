"""Read-only follow-up simulations; writes summaries under outputs only."""
from __future__ import annotations

import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.investigate_degenerate_geometry import mesh_topology
REPORT = ROOT / "outputs/reports/anatomical_ssm"
DATA = ROOT / "data/processed/anatomical_variation"
STL = ROOT / "data/raw/anatomical_variation/registered models/STL"


def analyze(bone: str) -> dict:
    subdir = REPORT / "degenerate_subjects" / bone
    files = sorted(subdir.glob("*.json"))
    group_pairs: Counter[tuple[int, int]] = Counter()
    for p in files:
        r = json.loads(p.read_text(encoding="utf-8"))
        for group in r["duplicate_coordinate_groups_original_node_ids"]:
            group_pairs.update(tuple(pair) for pair in itertools.combinations(group, 2))
    with np.load(DATA / f"{bone}_registered_shapes.npz", allow_pickle=False) as d:
        subjects = [str(x) for x in d["subject_ids"]]
        xyz_all = d["coordinates_all_nodes"][:, d["surface_node_indices"], :]
        node_ids = d["surface_node_ids"]
        faces = d["faces"]
        elem_ids = d["element_ids"]
        unused_ids = d["unused_node_ids"]
        unused_xyz = d["unused_node_coordinates"]
    id_to_i = {int(n): i for i, n in enumerate(node_ids)}
    pairs = sorted(group_pairs)
    pair_rows = []
    chunk = 5000
    for start in range(0, len(pairs), chunk):
        part = pairs[start:start+chunk]
        ia = np.asarray([id_to_i[a] for a, _ in part], dtype=np.int64)
        ib = np.asarray([id_to_i[b] for _, b in part], dtype=np.int64)
        dist = np.linalg.norm(xyz_all[:, ia, :] - xyz_all[:, ib, :], axis=2)
        exact_counts = np.count_nonzero(dist == 0, axis=0)
        for j, pair in enumerate(part):
            nonzero = dist[:, j][dist[:, j] > 0]
            pair_rows.append({"node_id_a": pair[0], "node_id_b": pair[1],
                              "subjects_exactly_coincident": int(exact_counts[j]),
                              "subjects_observed_as_duplicate_group": int(group_pairs[pair]),
                              "fraction_exactly_coincident": float(exact_counts[j] / len(subjects)),
                              "distance_min_when_not_coincident": float(nonzero.min()) if len(nonzero) else 0.0,
                              "distance_median_when_not_coincident": float(np.median(nonzero)) if len(nonzero) else 0.0,
                              "distance_max": float(dist[:, j].max())})
    pair_csv = REPORT / f"{bone}_duplicate_node_pair_consistency.csv"
    with pair_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0]) if pair_rows else ["node_id_a", "node_id_b"])
        w.writeheader(); w.writerows(pair_rows)
    pair_all = sum(r["subjects_exactly_coincident"] == 102 for r in pair_rows)
    pair_any = sum(r["subjects_exactly_coincident"] > 0 for r in pair_rows)

    # Approximate, non-exact pairs at thresholds tied to observed four-decimal
    # input precision. These are reported, never used as merge rules.
    near_rows = []
    near_summary = Counter()
    for si, sid in enumerate(subjects):
        tree = cKDTree(xyz_all[si])
        pairs_1e3 = tree.query_pairs(1e-3, output_type="ndarray")
        if len(pairs_1e3):
            dist = np.linalg.norm(xyz_all[si, pairs_1e3[:, 0]] - xyz_all[si, pairs_1e3[:, 1]], axis=1)
            select = (dist > 0) & (dist <= 1e-3)
            pairs_1e3, dist = pairs_1e3[select], dist[select]
            for (a, b), dd in zip(pairs_1e3, dist):
                near_rows.append([sid, int(node_ids[a]), int(node_ids[b]), float(dd)])
            near_summary[sid] = len(pairs_1e3)
        else:
            near_summary[sid] = 0
    near_csv = REPORT / f"{bone}_approximate_node_pairs_le_1e-3.csv"
    with near_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["subject_id", "node_id_a", "node_id_b", "distance_native_units"]); w.writerows(near_rows)

    # Apply union-of-zero-element-IDs as a single common removal mask.
    freq = {}
    with (REPORT / f"{bone}_degenerate_element_subject_frequency.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            freq[int(row["element_id"])] = int(row["subjects_zero_area"])
    union_ids = set(freq)
    union_mask = np.isin(elem_ids, np.asarray(sorted(union_ids), dtype=np.int64))
    union_records = []
    original_area_by_subj, remaining_area_by_subj = [], []
    for si, sid in enumerate(subjects):
        xyz = xyz_all[si]
        tri = xyz[faces]
        areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)*0.5
        original_area_by_subj.append(float(areas.sum()))
        remaining_area_by_subj.append(float(areas[~union_mask].sum()))
        topo = mesh_topology(faces[~union_mask], len(node_ids))
        union_records.append({"subject_id": sid, "remaining_exact_zero_area_elements": int(np.count_nonzero(areas[~union_mask] == 0)),
                             "remaining_elements": int(np.count_nonzero(~union_mask)),
                             "surface_area_fraction_retained": float(areas[~union_mask].sum()/areas.sum()),
                             "topology_after_union_mask": topo})

    unused_subject_records = []
    for si, sid in enumerate(subjects):
        ux = unused_xyz[si]
        same_surface = np.any(np.all(ux[:, None, :] == xyz_all[si][None, :, :], axis=2), axis=1) if len(ux) else np.zeros(0, bool)
        unused_subject_records.append({"subject_id": sid,
           "unused_nodes": [{"node_id": int(n), "xyz": c.tolist(), "coincident_with_surface": bool(hit)}
                            for n, c, hit in zip(unused_ids, ux, same_surface)]})

    # Sampled STL-versus-INP exact zero-area facet parity and triangulated facet match.
    stl_matches = []
    base = json.loads((REPORT / "degenerate_geometry_analysis.json").read_text(encoding="utf-8"))[bone]
    for sr in base["representative_stl_facet_checks"]:
        sid = Path(sr["file"]).name.split("_")[0]
        si = subjects.index(sid)
        structure = "distfemur" if bone == "femur" else "proxtibia"
        m = trimesh.load(STL / f"{sid}_{structure}_registered.stl", force="mesh", process=False)
        st = np.asarray(m.vertices)[np.asarray(m.faces)]
        inp = xyz_all[si][faces]
        # Compare rounded vertex triples per facet, ignoring vertex order and facet order.
        def signatures(t: np.ndarray) -> np.ndarray:
            q = np.round(t, 4)
            order = np.lexsort((q[:, :, 2], q[:, :, 1], q[:, :, 0]), axis=1)
            return np.take_along_axis(q, np.repeat(order[:, :, None], 3, axis=2), axis=1).reshape(len(q), 9)
        si_sig = signatures(st); inp_sig = signatures(inp)
        stl_unique, stl_counts = np.unique(si_sig, axis=0, return_counts=True)
        inp_unique, inp_counts = np.unique(inp_sig, axis=0, return_counts=True)
        row_dtype = np.dtype((np.void, stl_unique.dtype.itemsize * stl_unique.shape[1]))
        stl_view = np.ascontiguousarray(stl_unique).view(row_dtype).ravel()
        inp_view = np.ascontiguousarray(inp_unique).view(row_dtype).ravel()
        shared, is_, ii = np.intersect1d(stl_view, inp_view, return_indices=True)
        matched = int(np.minimum(stl_counts[is_], inp_counts[ii]).sum())
        stl_matches.append({"subject_id": sid, "stl_facets": int(len(st)), "inp_elements": int(len(inp)),
                            "rounded_coordinate_facet_multiset_overlap": matched,
                            "facet_overlap_fraction": float(matched/len(inp)),
                            "stl_zero_area_facets": int(sr["zero_area_facets"]),
                            "inp_zero_area_elements": int(np.count_nonzero(np.linalg.norm(np.cross(inp[:,1]-inp[:,0],inp[:,2]-inp[:,0]),axis=1)==0))})
    return {
        "bone": bone,
        "duplicate_node_pair_consistency": {"unique_pairs_ever_coincident": int(len(pair_rows)),
             "pairs_exactly_coincident_in_all_102": pair_all, "pairs_exactly_coincident_in_any": pair_any,
             "pair_csv": str(pair_csv.relative_to(ROOT))},
        "approximate_pairs_nonexact_within_1e-3": {"total_pairs": len(near_rows), "subjects_with_any": int(sum(v>0 for v in near_summary.values())),
             "csv": str(near_csv.relative_to(ROOT)), "distance_basis": "descriptive native coordinate distance; source prints four decimals"},
        "approach_B_union_mask": {"union_element_ids": len(union_ids), "element_fraction_removed": float(union_mask.mean()),
             "element_id_frequency_subject_min_median_max": [min(freq.values()) if freq else 0, float(np.median(list(freq.values()))) if freq else 0, max(freq.values()) if freq else 0],
             "surface_area_fraction_retained_min_median_max": [min(r['surface_area_fraction_retained'] for r in union_records),
                 float(np.median([r['surface_area_fraction_retained'] for r in union_records])),max(r['surface_area_fraction_retained'] for r in union_records)],
             "boundary_edge_count_min_median_max": [min(r['topology_after_union_mask']['boundary_edges'] for r in union_records),
                 int(np.median([r['topology_after_union_mask']['boundary_edges'] for r in union_records])),max(r['topology_after_union_mask']['boundary_edges'] for r in union_records)],
             "face_connected_component_count_min_median_max": [min(r['topology_after_union_mask']['face_connected_components'] for r in union_records),
                 int(np.median([r['topology_after_union_mask']['face_connected_components'] for r in union_records])),max(r['topology_after_union_mask']['face_connected_components'] for r in union_records)],
             "isolated_vertex_count_min_median_max": [min(r['topology_after_union_mask']['isolated_vertices'] for r in union_records),
                 int(np.median([r['topology_after_union_mask']['isolated_vertices'] for r in union_records])),max(r['topology_after_union_mask']['isolated_vertices'] for r in union_records)],
             "per_subject": union_records},
        "unused_node_audit": unused_subject_records,
        "stl_inp_facet_comparison_samples": stl_matches
    }


def main() -> None:
    results = {b: analyze(b) for b in ("femur", "tibia")}
    (REPORT / "correction_simulations.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    compact = {b: {k:v for k,v in r.items() if k not in ("approach_B_union_mask", "unused_node_audit")} for b,r in results.items()}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
