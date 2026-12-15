"""API contract tests for upload validation, result persistence, and safety gating."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api import create_app


def _image_bytes() -> bytes:
    image = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8), (64, 1)))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def test_experimental_upload_processes_and_persists_results(tmp_path: Path) -> None:
    models = tmp_path / "data" / "models"
    models.mkdir(parents=True)
    source_models = Path(__file__).resolve().parents[1] / "data" / "models"
    shutil.copy2(source_models / "femur_ssm.npz", models / "femur_ssm.npz")
    shutil.copy2(source_models / "tibia_ssm.npz", models / "tibia_ssm.npz")

    client = TestClient(create_app(tmp_path))
    response = client.post(
        "/api/reconstructions",
        files={"file": ("knee.png", _image_bytes(), "image/png")},
        data={"mode": "experimental"},
    )
    assert response.status_code == 202
    reconstruction_id = response.json()["reconstruction_id"]
    result = client.get(f"/api/reconstructions/{reconstruction_id}")
    body = result.json()
    assert body["status"] == "experimental_fitted"
    assert body["experimental"] is True
    assert body["fitting"]["evaluations"] > 0
    assert body["fitting"]["final_objective"] <= body["fitting"]["initial_objective"]
    assert "femur_mesh" in body["files"] and "tibia_mesh" in body["files"]
    assert client.get(body["files"]["fit_overlay"]).status_code == 200
    assert client.get(body["files"]["femur_mesh"]).status_code == 200
    assert client.get(body["files"]["preprocessed_image"]).status_code == 200


def test_physical_mode_requires_calibration_and_upload_is_validated(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    physical = client.post(
        "/api/reconstructions",
        files={"file": ("knee.png", _image_bytes(), "image/png")},
        data={"mode": "physical"},
    )
    assert physical.status_code == 409

    invalid = client.post(
        "/api/reconstructions",
        files={"file": ("knee.txt", b"not an image", "text/plain")},
        data={"mode": "experimental"},
    )
    assert invalid.status_code == 415
