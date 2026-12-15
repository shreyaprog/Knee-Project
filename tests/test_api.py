"""API contract tests for upload validation, result persistence, and safety gating."""

from __future__ import annotations

import io
import shutil
import threading
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api import create_app
import api as legacy_api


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


class _NonStartingThread:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass


def _legacy_image_bytes() -> bytes:
    return _image_bytes()


def test_legacy_active_job_conflict_and_terminal_resubmission(monkeypatch: object) -> None:
    monkeypatch.setattr(legacy_api.threading, "Thread", _NonStartingThread)
    legacy_api.JOBS.clear()
    client = TestClient(legacy_api.app)

    first = client.post(
        "/api/reconstructions",
        files={"ap_image": ("knee.png", _legacy_image_bytes(), "image/png")},
        data={"mode": "experimental_preview", "bone": "both"},
    )
    assert first.status_code == 200
    first_id = first.json()["id"]

    conflict = client.post(
        "/api/reconstructions",
        files={"ap_image": ("knee2.png", _legacy_image_bytes(), "image/png")},
        data={"mode": "experimental_preview", "bone": "both"},
    )
    assert conflict.status_code == 409
    detail = conflict.json()["detail"]
    assert detail["active_session_id"] == first_id
    assert detail["status"] == "running"

    legacy_api.JOBS[first_id]["status"] = "completed"
    second = client.post(
        "/api/reconstructions",
        files={"ap_image": ("knee3.png", _legacy_image_bytes(), "image/png")},
        data={"mode": "experimental_preview", "bone": "both"},
    )
    assert second.status_code == 200
    assert second.json()["id"] != first_id

    legacy_api.JOBS[second.json()["id"]]["status"] = "failed"
    status = client.get("/api/status").json()
    assert status["active_session_id"] is None

    third = client.post(
        "/api/reconstructions",
        files={"ap_image": ("knee4.png", _legacy_image_bytes(), "image/png")},
        data={"mode": "experimental_preview", "bone": "both"},
    )
    assert third.status_code == 200


def test_legacy_concurrent_submission_is_atomic(monkeypatch: object) -> None:
    real_thread = threading.Thread
    monkeypatch.setattr(legacy_api.threading, "Thread", _NonStartingThread)
    legacy_api.JOBS.clear()
    client = TestClient(legacy_api.app)
    barrier = threading.Barrier(2)
    responses = []

    def submit(name: str) -> None:
        barrier.wait()
        response = client.post(
            "/api/reconstructions",
            files={"ap_image": (name, _legacy_image_bytes(), "image/png")},
            data={"mode": "experimental_preview", "bone": "femur"},
        )
        responses.append(response)

    threads = [real_thread(target=submit, args=(f"knee-{index}.png",)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(response.status_code for response in responses) == [200, 409]

