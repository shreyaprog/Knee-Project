"""Local FastAPI adapter for the existing KneeVision reconstruction CLI."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import threading
import uuid
from io import BytesIO
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "reconstructions"
UPLOADS = ROOT / "outputs" / "web_uploads"
MODELS = ROOT / "data" / "models"
SYNTH_MODELS = ROOT / "data" / "synthetic" / "models"
OUT.mkdir(parents=True, exist_ok=True)
UPLOADS.mkdir(parents=True, exist_ok=True)
JOBS: dict[str, dict[str, Any]] = {}
LOCK = threading.Lock()
ACTIVE_STATUSES = {"queued", "running", "processing"}
TERMINAL_STATUSES = {"completed", "failed", "cancelled", "interrupted"}
ALLOWED = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_PIXELS = 80_000_000

app = FastAPI(title="KneeVision 3D API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])


def available_models() -> dict[str, bool]:
    return {bone: (MODELS / f"{bone}_ssm.npz").is_file() for bone in ("femur", "tibia")}


def model_runtime_status(bone: str, model_dir: Path = MODELS) -> dict[str, Any]:
    path = model_dir / f"{bone}_ssm.npz"
    if not path.is_file():
        return {"available": False, "physical_projection_ready": False, "provenance": None, "blocker": "model file is missing"}
    try:
        from src.ssm import StatisticalShapeModel
        model = StatisticalShapeModel.load(path, expected_bone=bone)
        ready = model.has_verified_physical_frame
        return {
            "available": True,
            "physical_projection_ready": ready,
            "provenance": model.training_metadata.get("source", "unspecified"),
            "coordinate_system": model.coordinate_system,
            "blocker": None if ready else "coordinate units or axis convention are not verified for physical X-ray projection",
        }
    except Exception as exc:
        return {"available": True, "physical_projection_ready": False, "provenance": None, "blocker": f"model failed validation: {exc}"}


def history() -> list[dict[str, Any]]:
    rows = []
    for meta_path in OUT.glob("*/reconstruction_metadata.json"):
        try:
            d = json.loads(meta_path.read_text(encoding="utf-8"))
            mesh_files = d.get("mesh_files") or d.get("reconstructed_meshes", {}) or d.get("generated_meshes", {})
            rows.append({"id": meta_path.parent.name, "date": d.get("created_at") or datetime.fromtimestamp(meta_path.stat().st_mtime).isoformat(timespec="minutes"), "bone_mode": d.get("bone_mode"), "final_loss": d.get("final_loss"), "underconstrained": d.get("is_underconstrained"), "synthetic_demo": bool(d.get("synthetic_demo")), "preview_only": bool(d.get("preview_only", d.get("is_reconstruction") is False)), "image_conditioned_fit": bool(d.get("image_conditioned_fit")), "relative_positioning": d.get("relative_positioning"), "workflow_type": d.get("workflow_type"), "mesh_files": mesh_files, "meshes": list(mesh_files.keys()), "warnings": d.get("warnings", [])})
        except (OSError, ValueError):
            continue
    return sorted(rows, key=lambda x: x["date"], reverse=True)


def find_active_job() -> dict[str, Any] | None:
    with LOCK:
        active = [
            job for job in JOBS.values()
            if str(job.get("status", "")).lower() in ACTIVE_STATUSES
        ]
    if not active:
        return None
    return sorted(active, key=lambda job: job.get("created_at", ""), reverse=True)[0]


@app.get("/api/status")
def status():
    models = available_models()
    model_status = {b: model_runtime_status(b) for b in ("femur", "tibia")}
    active = find_active_job()
    return {"status": "online", "models": models,
            "model_provenance": {b: model_status[b]["provenance"] for b in ("femur", "tibia")},
            "model_readiness": model_status,
            "sessions": len(history()), "completed": len(history()),
            "synthetic_demonstrations": sum("synthetic" in str(x["id"]).lower() for x in history()),
            "active_session_id": active["id"] if active else None,
            "active_status": active["status"] if active else None,
            "active_job": active,
            "runtime": sys.version.split()[0]}


@app.get("/api/history")
def get_history():
    return history()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Reconstruction job not found")
    return job


@app.post("/api/reconstructions")
async def create_reconstruction(
    ap_image: UploadFile | None = File(None),
    lateral_image: UploadFile | None = File(None),
    bone: str = Form("both"),
    mode: str = Form("experimental_preview"),
    phase1_iter: int = Form(25),
    phase2_iter: int = Form(35),
):
    if bone not in {"femur", "tibia", "both"}:
        raise HTTPException(400, "Bone selection must be femur, tibia, or both")
    if mode not in {"physical", "experimental_preview"}:
        raise HTTPException(400, "Mode must be physical or experimental_preview")
    if ap_image is None and lateral_image is None:
        raise HTTPException(400, "Upload an AP image, a lateral image, or both")
    if ap_image is not None and lateral_image is not None:
        raise HTTPException(
            422,
            "The experimental fitter currently accepts one uncalibrated view per session. Submit AP or lateral alone; combining views requires calibrated geometry.",
        )

    # Validate extension, size and actual image contents before saving anything.
    validated_uploads: list[tuple[str, str, bytes]] = []
    for upload, view in ((ap_image, "ap"), (lateral_image, "lateral")):
        if upload is None:
            continue
        ext = Path(upload.filename or "").suffix.lower()
        if ext not in ALLOWED:
            raise HTTPException(400, f"Unsupported image format {ext or '(none)'}. Use PNG, JPG, or TIFF. DICOM support is not available in the current adapter.")
        data = await upload.read()
        if not data or len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(400, "Each image must be non-empty and no larger than 100 MB")
        try:
            from PIL import Image as PILImage

            with PILImage.open(BytesIO(data)) as image:
                width, height = image.size
                image.verify()
            if width < 2 or height < 2 or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(400, "Image dimensions are invalid or exceed the 80 megapixel limit")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(400, f"Uploaded {view.upper()} file is not a readable PNG, JPEG, or TIFF image") from exc
        validated_uploads.append((view, ext, data))

    models = available_models()
    needed = ("femur", "tibia") if bone == "both" else (bone,)
    missing = [b for b in needed if not models[b]]
    if missing:
        raise HTTPException(400, f"Missing trained SSM model(s): {', '.join(missing)}. Train or supply the required 3D mesh SSM first.")
    if mode == "physical":
        blocked = [b for b in needed if not model_runtime_status(b)["physical_projection_ready"]]
        if blocked:
            raise HTTPException(409, f"Physical reconstruction is blocked for {', '.join(blocked)}: model coordinate units and axes must be verified against the millimetre projection frame.")
        raise HTTPException(409, "This upload route does not accept calibrated per-view camera geometry. Physical reconstruction remains unavailable here; use experimental preview or the CLI with verified models and calibrated geometry.")

    jid = uuid.uuid4().hex[:12]
    with LOCK:
        active = next(
            (job for job in JOBS.values() if str(job.get("status", "")).lower() in ACTIVE_STATUSES),
            None,
        )
        if active:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "A reconstruction is already running.",
                    "active_session_id": active["id"],
                    "status": active["status"],
                },
            )
        dest = OUT / jid
        dest.mkdir(parents=True)
        input_images: dict[str, str] = {}
        for view, ext, data in validated_uploads:
            fp = UPLOADS / f"{jid}_{view}{ext}"
            fp.write_bytes(data)
            input_images[view] = str(fp)
        JOBS[jid] = {"id": jid, "status": "running", "mode": mode, "stage": "Preprocessing the X-ray and fitting femur/tibia SSM parameters to image evidence", "created_at": datetime.now().isoformat(timespec="seconds"), "output_id": jid, "logs": []}
    threading.Thread(target=run_experimental_preview, args=(jid, dest, bone, input_images), daemon=True).start()
    return {"id": jid, "status": "running"}


def run_experimental_preview(jid: str, dest: Path, bone: str, input_images: dict[str, str]) -> None:
    """Fit SSM candidates to one uploaded view in arbitrary, uncalibrated units."""
    try:
        from PIL import Image as PILImage
        import numpy as np
        from src.config import ImageProcessingConfig
        from src.experimental_fitting import fit_single_view
        from src.image_processing import load_grayscale_image, preprocess_xray
        from src.mesh_utils import save_mesh
        from src.ssm import StatisticalShapeModel

        preprocessed_images: dict[str, str] = {}
        preprocessing_details: dict[str, Any] = {}
        processed_views = {}
        for view, path in input_images.items():
            processed = preprocess_xray(
                load_grayscale_image(path),
                config=ImageProcessingConfig(),
                auto_roi=True,
            )
            processed_views[view] = processed
            out_name = f"preprocessed_{view}.png"
            out_path = dest / out_name
            PILImage.fromarray(np.clip(processed.preprocessed * 255.0, 0, 255).astype(np.uint8)).save(out_path)
            preprocessed_images[view] = out_name
            preprocessing_details[view] = {
                "roi_box_pixels": list(processed.roi_box) if processed.roi_box else None,
                "resize_info": processed.resize_info,
                "warnings": processed.warnings,
            }

        needed = ("femur", "tibia") if bone == "both" else (bone,)
        ssms = {
            name: StatisticalShapeModel.load(MODELS / f"{name}_ssm.npz", expected_bone=name)
            for name in needed
        }
        fit_view = next(iter(processed_views))
        fit = fit_single_view(processed_views[fit_view], ssms, max_iter=12)
        warnings = [
            *fit.warnings,
            *processed_views[fit_view].warnings,
            "Fit coordinates are model-native arbitrary units; physical units, axes, and camera geometry are unverified.",
            "Single-view fitting is underconstrained. Relative depth is inferred from saved paired centroids; units, axes, and anatomical validity are unverified.",
        ]
        generated_meshes: dict[str, str] = {}
        mesh_files: dict[str, dict[str, str]] = {}
        geometry_stats: dict[str, Any] = {}
        for name, mesh in fit.meshes.items():
            stl_name, ply_name = f"{name}_preview.stl", f"{name}_preview.ply"
            save_mesh(mesh, dest / stl_name)
            save_mesh(mesh, dest / ply_name)
            generated_meshes[name] = stl_name
            mesh_files[name] = {"stl": stl_name, "ply": ply_name}
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            geometry_stats[name] = {
                "vertex_count": int(len(vertices)),
                "face_count": int(len(mesh.faces)),
                "bounds_native_units": np.asarray(mesh.bounds).tolist(),
                "centroid_native_units": np.asarray(mesh.centroid).tolist(),
                "extents_native_units": np.asarray(mesh.extents).tolist(),
                "surface_area_native_units_squared": float(mesh.area),
                "is_watertight": bool(mesh.is_watertight),
                "finite_vertices": bool(np.all(np.isfinite(vertices))),
            }

        overlay_name = "fit_overlay.png"
        PILImage.fromarray(fit.overlay).save(dest / overlay_name)
        evidence_files: dict[str, str] = {}
        for name, evidence in fit.evidence_masks.items():
            filename = f"{name}_image_evidence.png"
            PILImage.fromarray((evidence.astype(np.uint8) * 255)).save(dest / filename)
            evidence_files[name] = filename
        history_name = "optimization_history.json"
        (dest / history_name).write_text(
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
        with (dest / "optimization_history.csv").open("w", newline="", encoding="utf-8") as history_file:
            columns = ["eval", "total_loss"] + [f"{name}_loss" for name in fit.meshes] + [
                "observed_joint_gap_px", "projected_joint_gap_px", "joint_gap_loss"
            ]
            writer = csv.DictWriter(history_file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(fit.optimization_history)

        model_parameters = {
            name: {
                "shape_source": "SSM synthesized from fitted PCA coefficients",
                "fitted_to_uploaded_xray": True,
                **fit.parameters[name],
            }
            for name in fit.meshes
        }
        meta = {
            "id": jid,
            "created_at": JOBS[jid]["created_at"],
            "mode": "experimental_preview",
            "workflow_type": "single_view_image_conditioned_ssm_fit",
            "is_reconstruction": True,
            "preview_only": False,
            "image_conditioned_fit": True,
            "reconstruction_status": "image_conditioned_uncalibrated_candidate",
            "bone_mode": bone,
            "synthetic_demo": False,
            "ssm_provenance": "University of Denver registered coordinate PCA",
            "final_loss": fit.final_objective,
            "input_images": input_images,
            "preprocessed_images": preprocessed_images,
            "preprocessing": preprocessing_details,
            "fitting_view": fit_view,
            "fitting": {
                "executed": True,
                "converged": fit.converged,
                "objective_improved": fit.final_objective < fit.initial_objective,
                "initial_objective": fit.initial_objective,
                "final_objective": fit.final_objective,
                "objective_improvement": fit.initial_objective - fit.final_objective,
                "iterations": fit.iterations,
                "evaluations": fit.evaluations,
                "initial_parameters": fit.initial_parameters,
                "final_parameters": fit.parameters,
                "image_features": fit.image_features,
                "evidence_files": evidence_files,
                "overlay_file": overlay_name,
                "optimization_history_file": history_name,
            },
            "generated_meshes": generated_meshes,
            "mesh_files": mesh_files,
            "model_parameters": model_parameters,
            "mesh_geometry": geometry_stats,
            "model_coordinate_units": "unknown model-native units",
            "physical_calibration_ready": False,
            "is_underconstrained": True,
            "relative_positioning": {
                **fit.positioning,
                "verification": "estimated_unverified",
                "basis": "saved paired SSM centroids plus image-space-fitted vertical joint-gap shift and in-plane rotation; shared axes and depth remain unverified",
            },
            "warnings": warnings,
        }
        (dest / "reconstruction_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        with LOCK:
            JOBS[jid].update({"status": "completed", "stage": "Image-conditioned uncalibrated candidate fit completed", "result": meta, "logs": warnings})
    except Exception as exc:
        with LOCK:
            JOBS[jid].update({"status": "failed", "stage": "Experimental preview failed", "error": str(exc), "logs": []})


@app.post("/api/demo")
def create_synthetic_demo():
    """Reconstruct an existing held-out synthetic projection using saved SSMs."""
    models = {b: (SYNTH_MODELS / f"{b}_ssm.npz").is_file() for b in ("femur", "tibia")}
    if not all(models.values()):
        raise HTTPException(400, "Synthetic femur/tibia SSMs are missing. Run `python main.py synthetic-demo` to generate isolated demo models.")
    manifest_path = ROOT / "data" / "synthetic" / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise HTTPException(404, "No generated synthetic demonstration dataset is available. Generate it with scripts/generate_synthetic_data.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = [s for s in manifest.get("samples", []) if s.get("split") == "test"]
    if not samples:
        raise HTTPException(404, "The synthetic dataset has no held-out test projection.")
    sample = samples[0]
    files = sample.get("files", {})
    ap = Path(files.get("ap_projection", ""))
    lateral = Path(files.get("lateral_projection", ""))
    if not ap.is_absolute(): ap = ROOT / ap
    if not lateral.is_absolute(): lateral = ROOT / lateral
    sid = sample.get("sample_id")
    geometry = ROOT / "data" / "synthetic" / "metadata" / f"{sid}_meta.json"
    if not ap.is_file() or not lateral.is_file() or not geometry.is_file():
        raise HTTPException(404, "Synthetic test projection files are missing. Regenerate the synthetic dataset.")
    jid = f"synthetic-{uuid.uuid4().hex[:8]}"
    with LOCK:
        active = next(
            (job for job in JOBS.values() if str(job.get("status", "")).lower() in ACTIVE_STATUSES),
            None,
        )
        if active:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "A reconstruction is already running.",
                    "active_session_id": active["id"],
                    "status": active["status"],
                },
            )
        dest = OUT / jid
        dest.mkdir(parents=True)
        args = [sys.executable, str(ROOT / "scripts" / "reconstruct.py"), "--ap-image", str(ap), "--lateral-image", str(lateral), "--geometry-json", str(geometry), "--bone", "both", "--femur-ssm", str(SYNTH_MODELS / "femur_ssm.npz"), "--tibia-ssm", str(SYNTH_MODELS / "tibia_ssm.npz"), "--output-dir", str(dest)]
        JOBS[jid] = {"id": jid, "status": "running", "stage": "Running existing registration on held-out synthetic AP + lateral projections", "created_at": datetime.now().isoformat(timespec="seconds"), "output_id": jid, "logs": []}
    threading.Thread(target=run_job, args=(jid, args, dest, "both", True), daemon=True).start()
    return {"id": jid, "status": "running"}


def run_job(jid: str, args: list[str], dest: Path, bone: str, synthetic: bool = False):
    try:
        proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=3600)
        lines = (proc.stdout + "\n" + proc.stderr).splitlines()
        if proc.returncode:
            raise RuntimeError("\n".join(lines[-30:]) or f"Reconstruction exited with code {proc.returncode}")
        meta_path = dest / "reconstruction_metadata.json"
        if not meta_path.exists():
            raise RuntimeError("Pipeline exited successfully but did not write reconstruction metadata")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata.update({"id": jid, "created_at": JOBS[jid]["created_at"], "bone_mode": bone, "synthetic_demo": synthetic, "ssm_provenance": "synthetic procedural-mesh training data" if synthetic else "University of Denver registered coordinate PCA"})
        # Export PLY alongside the pipeline's STL using the pipeline mesh loader.
        from src.mesh_utils import load_mesh, save_mesh
        from src.evaluation import compute_geometric_measurements
        measures = {}
        mesh_files = {}
        for b, path in metadata.get("reconstructed_meshes", {}).items():
            mesh_path = Path(path)
            if not mesh_path.is_absolute():
                mesh_path = ROOT / mesh_path
            mesh = load_mesh(mesh_path)
            ply = mesh_path.with_suffix(".ply")
            save_mesh(mesh, ply)
            metadata["reconstructed_meshes"][b] = str(mesh_path.relative_to(dest)).replace("\\", "/")
            mesh_files[b] = {
                "stl": metadata["reconstructed_meshes"][b],
                "ply": str(ply.relative_to(dest)).replace("\\", "/"),
            }
            measures[b] = compute_geometric_measurements(mesh, b, units="mm").__dict__
        metadata["measurements"] = measures
        metadata["mesh_files"] = mesh_files
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        with LOCK:
            JOBS[jid].update({"status": "completed", "stage": "Results ready", "result": metadata, "logs": lines[-80:]})
    except Exception as exc:
        with LOCK:
            JOBS[jid].update({"status": "failed", "stage": "Reconstruction failed", "error": str(exc), "logs": []})


def output_file(session: str, name: str) -> Path:
    base = (OUT / session).resolve()
    path = (base / name).resolve()
    if base not in path.parents or not path.is_file():
        raise HTTPException(404, "Output file not found")
    return path


@app.get("/api/reconstructions/{session}/metadata")
def get_metadata(session: str):
    path = output_file(session, "reconstruction_metadata.json")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/reconstructions/{session}/input/{view}")
def get_input_image(session: str, view: str):
    if view not in {"ap", "lateral"}:
        raise HTTPException(404, "Input view not found")
    meta = json.loads(output_file(session, "reconstruction_metadata.json").read_text(encoding="utf-8"))
    raw = meta.get("input_images", {}).get(view) or meta.get("ap_image" if view == "ap" else "lateral_image")
    if not raw:
        raise HTTPException(404, f"No {view.upper()} input for this session")
    path = Path(raw).resolve()
    allowed_roots = (UPLOADS.resolve(), (ROOT / "data" / "synthetic").resolve())
    if not any(root in path.parents for root in allowed_roots) or not path.is_file():
        raise HTTPException(404, "Uploaded input image is unavailable")
    return FileResponse(path)


@app.get("/api/reconstructions/{session}/preprocessed/{view}")
def get_preprocessed_image(session: str, view: str):
    if view not in {"ap", "lateral"}:
        raise HTTPException(404, "Preprocessed image not found")
    meta = json.loads(output_file(session, "reconstruction_metadata.json").read_text(encoding="utf-8"))
    name = meta.get("preprocessed_images", {}).get(view)
    if not name:
        raise HTTPException(404, f"No preprocessed {view.upper()} image is available")
    return FileResponse(output_file(session, name), media_type="image/png")


@app.get("/api/reconstructions/{session}/report.pdf")
def report(session: str):
    folder = OUT / session
    meta_path = output_file(session, "reconstruction_metadata.json")
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError:
        raise HTTPException(501, "PDF reporting requires ReportLab. Install requirements.txt")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    pdf = folder / "report.pdf"
    doc = SimpleDocTemplate(str(pdf), pagesize=letter)
    if data.get("is_reconstruction") is False:
        styles = __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()
        story = [
            Paragraph("KneeVision 3D | Experimental SSM Preview", styles["Title"]),
            Paragraph(f"Session {session} | {data.get('created_at', '')}", styles["Normal"]),
            Spacer(1, 16),
            Paragraph("The uploaded X-ray was validated and preprocessed. No 2D-to-3D fit or patient-specific reconstruction was performed. Meshes show population mean SSM shapes in model-native coordinates.", styles["BodyText"]),
            Spacer(1, 10),
            Paragraph("Physical units, axes, X-ray projection calibration and clinical accuracy are not established by this preview.", styles["BodyText"]),
            Paragraph("Warnings: " + "; ".join(data.get("warnings", [])), styles["BodyText"]),
        ]
        doc.build(story)
        return FileResponse(pdf, filename=f"kneevision-{session}-preview.pdf")
    story = [Paragraph("KneeVision 3D | Reconstruction Report", __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()["Title"]), Paragraph(f"Session {session} · {data.get('created_at', '')}", __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()["Normal"]), Spacer(1, 16), Paragraph("Research and educational output. Not clinically validated. AP-only reconstruction is underconstrained; projection geometry is assumed unless calibrated inputs were supplied.", __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()["BodyText"]), Spacer(1, 14), Paragraph(f"Bone selection: {data.get('bone_mode')} · Final objective: {data.get('final_loss', 'n/a')}", __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()["Normal"])]
    if data.get("synthetic_demo"):
        story.extend([Spacer(1, 10), Paragraph("Synthetic demonstration: held-out projections were generated from procedural mesh approximations. This report does not claim clinical accuracy or validated predictive 3D accuracy.", __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()["BodyText"])])
    rows = [["Bone", "Length (mm)", "Width/length", "Surface area (mm²)"]]
    for b, m in data.get("measurements", {}).items():
        rows.append([b.title(), f"{m['bone_length']:.2f}", f"{m['width_to_length_ratio']:.3f}", f"{m['surface_area']:.1f}"])
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#123047")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .4, colors.grey), ("PADDING", (0,0), (-1,-1), 7)]))
    story.extend([t, Spacer(1, 12), Paragraph("Geometric values are derived from reconstructed mesh coordinates in the model's documented mm frame. They are not validated anatomical measurements.", __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()["BodyText"]), Paragraph("Warnings: " + "; ".join(data.get("warnings", [])), __import__("reportlab.lib.styles", fromlist=["getSampleStyleSheet"]).getSampleStyleSheet()["BodyText"])] )
    doc.build(story)
    return FileResponse(pdf, filename=f"kneevision-{session}-report.pdf")


@app.get("/api/reconstructions/{session}/{filename}")
def get_output(session: str, filename: str):
    path = output_file(session, filename)
    return FileResponse(path, filename=path.name)
