"""FastAPI application for upload-driven knee reconstruction.

The API deliberately separates the safe experimental workflow from calibrated
2-D/3-D registration. Experimental requests return image-conditioned SSM
candidate meshes and never claim a calibrated clinical reconstruction.
"""

from __future__ import annotations

import csv
import json
import uuid
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from src.config import ImageProcessingConfig, ProjectionViewConfig
from src.drr import ProjectionGeometry
from src.experimental_fitting import fit_single_view
from src.image_processing import preprocess_xray
from src.mesh_utils import save_mesh, validate_mesh
from src.reconstruction import KneeReconstructor
from src.ssm import StatisticalShapeModel


ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class ReconstructionStore:
    """Filesystem-backed result store kept separate from data and model files."""

    def __init__(self, project_root: Path) -> None:
        self.root = project_root / "outputs" / "reconstructions"
        self.root.mkdir(parents=True, exist_ok=True)
        self.models = project_root / "data" / "models"

    def session_dir(self, reconstruction_id: str) -> Path:
        return self.root / reconstruction_id

    def metadata_path(self, reconstruction_id: str) -> Path:
        return self.session_dir(reconstruction_id) / "metadata.json"

    def read_metadata(self, reconstruction_id: str) -> Dict[str, Any]:
        path = self.metadata_path(reconstruction_id)
        if not path.exists():
            raise FileNotFoundError(reconstruction_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def write_metadata(self, reconstruction_id: str, metadata: Dict[str, Any]) -> None:
        path = self.metadata_path(reconstruction_id)
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_upload(upload: UploadFile, payload: bytes) -> None:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported image format.")
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the 25 MB limit.")
    try:
        with Image.open(__import__("io").BytesIO(payload)) as image:
            image.verify()
        with Image.open(__import__("io").BytesIO(payload)) as image:
            if image.width < 16 or image.height < 16:
                raise HTTPException(status_code=422, detail="Image dimensions must be at least 16x16 pixels.")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid image.") from exc


def _geometry_from_payload(payload: Optional[str], view_name: str, width: int, height: int) -> ProjectionGeometry:
    if not payload:
        raise HTTPException(
            status_code=409,
            detail="Physical reconstruction requires explicit calibrated geometry; none was supplied.",
        )
    try:
        values = json.loads(payload)
        values["view_name"] = view_name
        values["image_width"] = width
        values["image_height"] = height
        values["is_calibrated"] = bool(values.get("is_calibrated", False))
        config = ProjectionViewConfig(**values)
    except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid projection geometry: {exc}") from exc
    if not config.is_calibrated:
        raise HTTPException(status_code=409, detail="Physical reconstruction is blocked for uncalibrated geometry.")
    return ProjectionGeometry(config)


def _base_metadata(reconstruction_id: str, mode: str, original_name: str) -> Dict[str, Any]:
    return {
        "reconstruction_id": reconstruction_id,
        "created_at": _now(),
        "mode": mode,
        "status": "processing",
        "experimental": mode == "experimental",
        "physically_calibrated": mode == "physical",
        "clinical_accuracy_claim": False,
        "original_filename": original_name,
        "files": {},
        "warnings": [],
    }


def _process_session(
    store: ReconstructionStore,
    reconstruction_id: str,
    mode: str,
    geometry_json: Optional[str],
) -> None:
    session = store.session_dir(reconstruction_id)
    meta = store.read_metadata(reconstruction_id)
    try:
        image_path = session / "original" / meta["original_filename"]
        processed = preprocess_xray(image_path, config=ImageProcessingConfig(target_size=(128, 128)))
        preprocessed_path = session / "preprocessed.png"
        Image.fromarray(np.clip(processed.preprocessed * 255, 0, 255).astype(np.uint8)).save(preprocessed_path)
        meta["files"]["original_image"] = f"/api/reconstructions/{reconstruction_id}/files/{image_path.name}"
        meta["files"]["preprocessed_image"] = f"/api/reconstructions/{reconstruction_id}/files/{preprocessed_path.name}"
        meta["preprocessing"] = {
            "resize_info": processed.resize_info,
            "roi_box": processed.roi_box,
            "warnings": processed.warnings,
        }

        femur = StatisticalShapeModel.load(store.models / "femur_ssm.npz", expected_bone="femur")
        tibia = StatisticalShapeModel.load(store.models / "tibia_ssm.npz", expected_bone="tibia")
        meta["ssm"] = {
            "femur": {"num_vertices": femur.num_vertices, "num_modes": femur.num_modes},
            "tibia": {"num_vertices": tibia.num_vertices, "num_modes": tibia.num_modes},
        }

        if mode == "experimental":
            # No millimetre camera, DRR attenuation, SID, or SOD assumptions are used here.
            fit = fit_single_view(processed, {"femur": femur, "tibia": tibia}, max_iter=12)
            meshes = fit.meshes
            meta["status"] = "experimental_fitted"
            meta["workflow"] = "single-view arbitrary-unit edge/silhouette fitting"
            meta["image_conditioned_fit"] = True
            meta["underconstrained"] = True
            meta["relative_positioning"] = fit.positioning
            meta["final_loss"] = fit.final_objective
            meta["warnings"].extend([
                *fit.warnings,
                "Mesh coordinates use unknown model-native units and are not physically calibrated.",
            ])
            meta["fitting"] = {
                "initial_objective": fit.initial_objective,
                "final_objective": fit.final_objective,
                "objective_improvement": fit.initial_objective - fit.final_objective,
                "objective_improved": fit.final_objective < fit.initial_objective,
                "iterations": fit.iterations,
                "evaluations": fit.evaluations,
                "converged": fit.converged,
                "image_features": fit.image_features,
                "initial_parameters": fit.initial_parameters,
                "final_parameters": fit.parameters,
                "positioning": fit.positioning,
            }
            meta["estimated_model_parameters"] = fit.parameters
            overlay_path = session / "fit_overlay.png"
            Image.fromarray(fit.overlay).save(overlay_path)
            meta["files"]["fit_overlay"] = f"/api/reconstructions/{reconstruction_id}/files/{overlay_path.name}"
            evidence_files = {}
            for name, evidence in fit.evidence_masks.items():
                evidence_path = session / f"{name}_image_evidence.png"
                Image.fromarray((evidence.astype(np.uint8) * 255)).save(evidence_path)
                evidence_files[name] = f"/api/reconstructions/{reconstruction_id}/files/{evidence_path.name}"
            history_json = session / "optimization_history.json"
            history_json.write_text(
                json.dumps(
                    {
                        "initial_objective": fit.initial_objective,
                        "final_objective": fit.final_objective,
                        "history": fit.optimization_history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            with (session / "optimization_history.csv").open("w", newline="", encoding="utf-8") as history_file:
                columns = ["eval", "total_loss"] + [f"{name}_loss" for name in meshes] + [
                    "observed_joint_gap_px", "projected_joint_gap_px", "joint_gap_loss"
                ]
                writer = csv.DictWriter(history_file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(fit.optimization_history)
            meta["fitting"]["evidence_files"] = evidence_files
            meta["fitting"]["optimization_history_json"] = f"/api/reconstructions/{reconstruction_id}/files/{history_json.name}"
            meta["fitting"]["optimization_history_csv"] = f"/api/reconstructions/{reconstruction_id}/files/optimization_history.csv"
        else:
            # The safety gate is enforced before entering the existing optimizer.
            geometry = _geometry_from_payload(geometry_json, "AP", processed.original.shape[1], processed.original.shape[0])
            reconstructor = KneeReconstructor(femur_ssm=femur, tibia_ssm=tibia)
            result = reconstructor.reconstruct(ap_image=image_path, ap_geometry=geometry)
            meshes = result.reconstructed_meshes
            meta["status"] = "completed"
            meta["workflow"] = "calibrated AP 2-D/3-D registration"
            meta["underconstrained"] = result.is_underconstrained
            meta["final_loss"] = result.final_loss
            meta["warnings"].extend(result.warnings)
            meta["estimated_model_parameters"] = {
                bone: {"pose": asdict(pose), "pca_coefficients": coeff.tolist()}
                for bone, pose in result.optimized_poses.items()
                for coeff in [result.optimized_coefficients[bone]]
            }

        for bone, mesh in meshes.items():
            validation = validate_mesh(mesh)
            if not validation.is_valid:
                raise ValueError(f"Generated {bone} mesh failed validation: {validation.warnings}")
            filename = f"{bone}_reconstructed.stl"
            save_mesh(mesh, session / filename)
            meta["files"][f"{bone}_mesh"] = f"/api/reconstructions/{reconstruction_id}/files/{filename}"
            meta.setdefault("mesh_validation", {})[bone] = asdict(validation)
            meta.setdefault("mesh_geometry", {})[bone] = {
                "vertex_count": int(len(mesh.vertices)),
                "face_count": int(len(mesh.faces)),
                "bounds_native_units": np.asarray(mesh.bounds).tolist(),
                "centroid_native_units": np.asarray(mesh.vertices, dtype=np.float64).mean(axis=0).tolist(),
                "extents_native_units": np.asarray(mesh.extents).tolist(),
                "surface_area_native_units_squared": float(mesh.area),
                "is_watertight": bool(mesh.is_watertight),
            }
        meta["completed_at"] = _now()
    except Exception as exc:  # Persist failure details for polling clients.
        meta["status"] = "failed"
        meta["error"] = str(exc)
    store.write_metadata(reconstruction_id, meta)


def create_app(project_root: Optional[Path] = None) -> FastAPI:
    root = Path(project_root or Path(__file__).resolve().parent.parent)
    store = ReconstructionStore(root)
    active_jobs: Dict[str, Dict[str, Any]] = {}
    active_lock = threading.Lock()
    app = FastAPI(title="Knee Reconstruction API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        with active_lock:
            active = next(iter(active_jobs.values()), None)
        history = []
        for session_dir in (store.root.iterdir() if store.root.exists() else []):
            if (session_dir / "metadata.json").is_file():
                try:
                    history.append(store.read_metadata(session_dir.name))
                except (OSError, ValueError, json.JSONDecodeError):
                    continue
        return {
            "status": "online",
            "active_session_id": active["reconstruction_id"] if active else None,
            "active_status": active["status"] if active else None,
            "sessions": len(history),
            "completed": sum(item.get("status") in {"completed", "experimental_fitted"} for item in history),
        }

    @app.get("/api/history")
    def get_history() -> list[Dict[str, Any]]:
        rows = []
        for session_dir in (store.root.iterdir() if store.root.exists() else []):
            try:
                rows.append(store.read_metadata(session_dir.name))
            except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
                continue
        return sorted(rows, key=lambda item: item.get("created_at", ""), reverse=True)

    @app.post("/api/reconstructions", status_code=202)
    async def create_reconstruction(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        mode: str = Form("experimental"),
        geometry_json: Optional[str] = Form(None),
    ) -> Dict[str, Any]:
        mode = mode.lower().strip()
        if mode not in {"experimental", "physical"}:
            raise HTTPException(status_code=422, detail="mode must be 'experimental' or 'physical'.")
        if mode == "physical" and not geometry_json:
            raise HTTPException(
                status_code=409,
                detail="Physical reconstruction requires explicit calibrated geometry; none was supplied.",
            )
        payload = await file.read()
        _validate_upload(file, payload)
        reconstruction_id = uuid.uuid4().hex
        suffix = Path(file.filename or "upload.png").suffix.lower()
        safe_name = f"uploaded{suffix}"
        with active_lock:
            if active_jobs:
                active = next(iter(active_jobs.values()))
                raise HTTPException(
                    status_code=409,
                    detail={
                        "message": "A reconstruction is already running.",
                        "active_session_id": active["reconstruction_id"],
                        "status": active["status"],
                    },
                )
            session = store.session_dir(reconstruction_id)
            (session / "original").mkdir(parents=True, exist_ok=False)
            (session / "original" / safe_name).write_bytes(payload)
            metadata = _base_metadata(reconstruction_id, mode, safe_name)
            store.write_metadata(reconstruction_id, metadata)
            active_jobs[reconstruction_id] = {"reconstruction_id": reconstruction_id, "status": "processing"}

        def process_and_unregister() -> None:
            try:
                _process_session(store, reconstruction_id, mode, geometry_json)
            finally:
                with active_lock:
                    active_jobs.pop(reconstruction_id, None)

        background_tasks.add_task(process_and_unregister)
        return {"reconstruction_id": reconstruction_id, "status": "processing", "mode": mode,
                "result_url": f"/api/reconstructions/{reconstruction_id}"}

    @app.get("/api/reconstructions/{reconstruction_id}")
    def get_reconstruction(reconstruction_id: str) -> Dict[str, Any]:
        try:
            return store.read_metadata(reconstruction_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Reconstruction not found.") from exc

    @app.get("/api/reconstructions/{reconstruction_id}/files/{filename}")
    def get_file(reconstruction_id: str, filename: str) -> FileResponse:
        session = store.session_dir(reconstruction_id).resolve()
        path = (session / filename).resolve()
        if session not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="Result file not found.")
        return FileResponse(path)

    return app


app = create_app()
