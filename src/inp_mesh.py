"""Strict reader for the registered Abaqus S3 meshes in the DU dataset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class InpMesh:
    node_ids: np.ndarray
    coordinates: np.ndarray
    element_ids: np.ndarray
    element_node_ids: np.ndarray
    surface_node_indices: np.ndarray
    unused_node_ids: np.ndarray
    unused_node_coordinates: np.ndarray
    faces: np.ndarray


def read_inp(path: str | Path) -> InpMesh:
    """Read *NODE and triangular *ELEMENT sections without renumbering IDs.

    Vertices are sorted by their original node identifier; element ordering and
    connectivity are retained verbatim in ``element_node_ids``.
    """
    path = Path(path)
    nodes: dict[int, tuple[float, float, float]] = {}
    elements: list[tuple[int, int, int, int]] = []
    element_ids_seen: set[int] = set()
    section = ""
    element_type = None
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            directive = line.split(",", 1)[0].strip().upper()
            section = directive
            if directive == "*ELEMENT":
                opts = [p.strip() for p in line.split(",")[1:]]
                element_type = next((p.split("=", 1)[1].strip().upper() for p in opts if p.upper().startswith("TYPE=")), None)
                if element_type != "S3":
                    raise ValueError(f"{path}:{line_no}: expected S3 element block, got {element_type!r}")
            continue
        fields = [part.strip() for part in line.split(",")]
        try:
            if section == "*NODE":
                if len(fields) < 4:
                    raise ValueError("node row requires ID and XYZ")
                node_id = int(fields[0])
                xyz = tuple(float(v) for v in fields[1:4])
                if node_id in nodes:
                    raise ValueError(f"duplicate node identifier {node_id}")
                if not np.all(np.isfinite(xyz)):
                    raise ValueError(f"non-finite coordinate for node {node_id}")
                nodes[node_id] = xyz
            elif section == "*ELEMENT":
                if len(fields) != 4:
                    raise ValueError("S3 row requires element ID and exactly 3 node IDs")
                row = tuple(int(v) for v in fields)
                if len(set(row[1:])) != 3:
                    raise ValueError(f"element {row[0]} repeats a node identifier")
                if row[0] in element_ids_seen:
                    raise ValueError(f"duplicate element identifier {row[0]}")
                element_ids_seen.add(row[0])
                elements.append(row)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: malformed {section} row: {exc}") from exc
    if not nodes or not elements:
        raise ValueError(f"{path}: missing node or S3 element data")
    node_ids = np.asarray(sorted(nodes), dtype=np.int64)
    coords = np.asarray([nodes[int(i)] for i in node_ids], dtype=np.float64)
    elem = np.asarray(elements, dtype=np.int64)
    index = {int(node_id): i for i, node_id in enumerate(node_ids)}
    refs = set(map(int, elem[:, 1:].ravel()))
    missing = sorted(refs.difference(index))
    if missing:
        raise ValueError(f"{path}: elements reference missing node IDs (first 10): {missing[:10]}")
    surface_ids = np.asarray(sorted(refs), dtype=np.int64)
    surface_index = np.asarray([index[int(i)] for i in surface_ids], dtype=np.int64)
    faces = np.asarray([[index[int(i)] for i in row] for row in elem[:, 1:]], dtype=np.int64)
    unused_ids = np.asarray(sorted(set(index).difference(refs)), dtype=np.int64)
    unused_coords = np.asarray([nodes[int(i)] for i in unused_ids], dtype=np.float64).reshape(-1, 3)
    return InpMesh(node_ids, coords, elem[:, 0].copy(), elem[:, 1:].copy(), surface_index, unused_ids, unused_coords, faces)


def assert_same_topology(reference: InpMesh, other: InpMesh, label: str = "mesh") -> None:
    """Require exact node identifier and ordered element connectivity equality."""
    if not np.array_equal(reference.node_ids, other.node_ids):
        raise ValueError(f"{label}: node identifier set differs")
    if not np.array_equal(reference.element_ids, other.element_ids):
        raise ValueError(f"{label}: element IDs/order differ")
    if not np.array_equal(reference.element_node_ids, other.element_node_ids):
        raise ValueError(f"{label}: element connectivity/order differs")
