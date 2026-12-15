from pathlib import Path

import numpy as np
import pytest

from src.inp_mesh import assert_same_topology, read_inp


def test_reader_preserves_ids_connectivity_and_unused_nodes(tmp_path: Path) -> None:
    path = tmp_path / "sample.inp"
    path.write_text("""*NODE\n30, 0, 0, 1\n10, 0, 0, 0\n20, 1, 0, 0\n40, 0, 1, 0\n*ELEMENT, TYPE=S3\n9, 10, 20, 30\n""", encoding="utf-8")
    mesh = read_inp(path)
    assert mesh.node_ids.tolist() == [10, 20, 30, 40]
    assert mesh.element_node_ids.tolist() == [[10, 20, 30]]
    assert mesh.unused_node_ids.tolist() == [40]
    assert mesh.faces.tolist() == [[0, 1, 2]]


def test_reader_rejects_duplicate_node_ids(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.inp"
    path.write_text("*NODE\n1,0,0,0\n1,1,0,0\n*ELEMENT, TYPE=S3\n1,1,1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate node"):
        read_inp(path)


def test_reader_rejects_missing_connectivity_reference(tmp_path: Path) -> None:
    path = tmp_path / "missing.inp"
    path.write_text("*NODE\n1,0,0,0\n2,1,0,0\n*ELEMENT, TYPE=S3\n1,1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing node IDs"):
        read_inp(path)


def test_topology_validator_detects_connectivity_change(tmp_path: Path) -> None:
    a, b = tmp_path / "a.inp", tmp_path / "b.inp"
    header = "*NODE\n1,0,0,0\n2,1,0,0\n3,0,1,0\n"
    a.write_text(header + "*ELEMENT, TYPE=S3\n1,1,2,3\n", encoding="utf-8")
    b.write_text(header + "*ELEMENT, TYPE=S3\n1,1,3,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="connectivity"):
        assert_same_topology(read_inp(a), read_inp(b))
