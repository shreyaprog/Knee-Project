"""Tests for Kaggle knee X-ray dataset discovery, metadata parsing, and inspection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.inspect_kaggle_data import save_preview_grid
from src.kaggle_dataset import KaggleKneeDataset


def _write_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def test_recursive_discovery_formats_metadata_and_duplicates(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    img1 = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
    img2 = rng.integers(0, 255, size=(80, 60), dtype=np.uint8)
    img3 = rng.integers(0, 65535, size=(48, 48), dtype=np.uint16)

    # Expert 1 folder structure with K&L grade subfolders
    _write_png(tmp_path / "MedicalExpert-I" / "0Normal" / "knee_a.png", img1)
    # Exact duplicate of knee_a.png in Expert-II with conflicting K&L folder grade
    _write_png(tmp_path / "MedicalExpert-II" / "2Mild" / "knee_a_dup.png", img1)

    # Different formats (JPG, TIF) without folder K&L grade, annotated via CSV
    Image.fromarray(img2).save(tmp_path / "extra" / "knee_b.jpg" if False else tmp_path / "knee_b.jpg")
    (tmp_path / "nested").mkdir(parents=True, exist_ok=True)
    Image.fromarray(img3).save(tmp_path / "nested" / "knee_c.tif")

    # Corrupted / invalid image
    bad_file = tmp_path / "nested" / "corrupt.png"
    bad_file.write_bytes(b"not_a_real_png_header")

    # Companion CSV metadata with two experts + missing label
    df = pd.DataFrame(
        [
            {"filename": "knee_b.jpg", "patient_id": "P001", "expert_1_kl": 1, "expert_2_kl": 3, "view": "AP"},
            {"filename": "knee_c.tif", "patient_id": "P002", "expert_1_kl": 4},
        ]
    )
    df.to_csv(tmp_path / "labels.csv", index=False)

    # Companion JSON metadata
    (tmp_path / "notes.json").write_text(
        json.dumps({"knee_a.png": {"patient_id": "P000"}}), encoding="utf-8"
    )

    dataset = KaggleKneeDataset(tmp_path, compute_hashes=True)
    summary = dataset.summarize()

    assert summary["total_files_discovered"] == 5
    assert summary["valid_images"] == 4
    assert summary["invalid_images"] == 1
    assert summary["duplicate_summary"]["exact_duplicate_groups"] == 1
    assert summary["scientific_notes"]["contains_3d_ground_truth"] is False

    # Check discordant expert labels for knee_b.jpg are preserved and flagged inconsistent
    rec_b = [r for r in dataset.records if r.image_path.name == "knee_b.jpg"][0]
    assert rec_b.has_inconsistent_labels is True
    assert rec_b.kl_grade is None
    assert rec_b.expert_labels["expert_1_kl"] == 1
    assert rec_b.expert_labels["expert_2_kl"] == 3
    assert rec_b.view_designation == "AP"

    # Check knee_c.tif has 16-bit depth and view_designation stays None (never fabricated)
    rec_c = [r for r in dataset.records if r.image_path.name == "knee_c.tif"][0]
    assert rec_c.original_bit_depth == 16
    assert rec_c.kl_grade == 4
    assert rec_c.view_designation is None

    # Check preview grid generation
    grid_path = tmp_path / "grid.png"
    saved = save_preview_grid(dataset.valid_records, grid_path, max_images=4)
    assert saved is not None and saved.exists()


def test_missing_directory_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    try:
        KaggleKneeDataset(missing)
    except FileNotFoundError:
        return
    raise AssertionError("Expected FileNotFoundError for missing dataset directory.")
