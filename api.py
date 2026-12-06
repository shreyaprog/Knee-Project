"""Local FastAPI adapter for the existing KneeVision reconstruction CLI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import uuid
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
OUT.mkdir(parents=True, exist_ok=True)
UPLOADS.mkdir(parents=True, exist_ok=True)
JOBS: dict[str, dict[str, Any]] = {}
LOCK = threading.Lock()
ALLOWED = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

app = FastAPI(title="KneeVision 3D API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])


def available_models() -> dict[str, bool]:
    return {bone: (MODELS / f"{bone}_ssm.npz").is_file() for bone in ("femur", "tibia")}


def history() -> list[dict[str, Any]]:
    rows = []
    for meta_path in OUT.glob("*/reconstruction_metadata.json"):
        try:
            d = json.loads(meta_path.read_text(encoding="utf-8"))
            rows.append({"id": meta_path.parent.name, "date": datetime.fromtimestamp(meta_path.stat().st_mtime).isoformat(timespec="minutes"), "bone_mode": d.get("bone_mode"), "final_loss": d.get("final_loss"), "underconstrained": d.get("is_underconstrained"), "synthetic_demo": bool(d.get("synthetic_demo")), "meshes": list(d.get("reconstructed_meshes", {}).keys()), "warnings": d.get("warnings", [])})
        except (OSError, ValueError):
            continue
    return sorted(rows, key=lambda x: x["date"], reverse=True)


@app.get("/api/status")
def status():
    models = available_models()
    return {"status": "online", "models": models, "model_provenance": {b: ("synthetic procedural-mesh SSM" if present else None) for b, present in models.items()}, "sessions": len(history()), "completed": len(history()), "synthetic_demonstrations": sum("synthetic" in str(x["id"]).lower() for x in history()), "runtime": sys.version.split()[0]}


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
    phase1_iter: int = Form(25),
    phase2_iter: int = Form(35),
):
    if bone not in {"femur", "tibia", "both"}:
        raise HTTPException(400, "Bone selection must be femur, tibia, or both")
    if ap_image is None and lateral_image is None:
        raise HTTPException(400, "Upload an AP image, a lateral image, or both")
    models = available_models()
    needed = ("femur", "tibia") if bone == "both" else (bone,)
    missing = [b for b in needed if not models[b]]
    if missing:
        raise HTTPException(400, f"Missing trained SSM model(s): {', '.join(missing)}. Train or supply the required 3D mesh SSM first.")
    jid = uuid.uuid4().hex[:12]
    dest = OUT / jid
    dest.mkdir(parents=True)
    args = [sys.executable, str(ROOT / "scripts" / "reconstruct.py"), "--bone", bone, "--output-dir", str(dest), "--phase1-iter", str(max(1, min(100, phase1_iter))), "--phase2-iter", str(max(1, min(100, phase2_iter)))]
    for upload, flag, view in ((ap_image, "--ap-image", "AP"), (lateral_image, "--lateral-image", "Lateral")):
        if upload is None:
            continue
        ext = Path(upload.filename or "").suffix.lower()
        if ext not in ALLOWED:
            raise HTTPException(400, f"Unsupported image format {ext or '(none)'}. Use PNG, JPG, or TIFF. DICOM support is not available in the current adapter.")
        data = await upload.read()
        if not data or len(data) > 100 * 1024 * 1024:
            raise HTTPException(400, "Each image must be non-empty and no larger than 100 MB")
        fp = UPLOADS / f"{jid}_{view.lower()}{ext}"
        fp.write_bytes(data)
        args.extend([flag, str(fp)])
    with LOCK:
        JOBS[jid] = {"id": jid, "status": "running", "stage": "Image uploaded; running existing two-phase reconstruction", "created_at": datetime.now().isoformat(timespec="seconds"), "output_id": jid, "logs": []}
    threading.Thread(target=run_job, args=(jid, args, dest, bone), daemon=True).start()
    return {"id": jid, "status": "running"}


@app.post("/api/demo")
def create_synthetic_demo():
    """Reconstruct an existing held-out synthetic projection using saved SSMs."""
    models = available_models()
    if not all(models.values()):
        raise HTTPException(400, "The femur and tibia SSM models are required for the synthetic demonstration.")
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
    dest = OUT / jid
    dest.mkdir(parents=True)
    args = [sys.executable, str(ROOT / "scripts" / "reconstruct.py"), "--ap-image", str(ap), "--lateral-image", str(lateral), "--geometry-json", str(geometry), "--bone", "both", "--output-dir", str(dest)]
    with LOCK:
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
        metadata.update({"id": jid, "created_at": JOBS[jid]["created_at"], "bone_mode": bone, "synthetic_demo": synthetic, "ssm_provenance": "synthetic procedural-mesh training data"})
        # Export PLY alongside the pipeline's STL using the pipeline mesh loader.
        from src.mesh_utils import load_mesh, save_mesh
        from src.evaluation import compute_geometric_measurements
        measures = {}
        for b, path in metadata.get("reconstructed_meshes", {}).items():
            mesh_path = Path(path)
            if not mesh_path.is_absolute():
                mesh_path = ROOT / mesh_path
            mesh = load_mesh(mesh_path)
            ply = mesh_path.with_suffix(".ply")
            save_mesh(mesh, ply)
            metadata["reconstructed_meshes"][b] = str(mesh_path.relative_to(dest)).replace("\\", "/")
            measures[b] = compute_geometric_measurements(mesh, b, units="mm").__dict__
        metadata["measurements"] = measures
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
    raw = meta.get("ap_image" if view == "ap" else "lateral_image")
    if not raw:
        raise HTTPException(404, f"No {view.upper()} input for this session")
    path = Path(raw).resolve()
    allowed_roots = (UPLOADS.resolve(), (ROOT / "data" / "synthetic").resolve())
    if not any(root in path.parents for root in allowed_roots) or not path.is_file():
        raise HTTPException(404, "Uploaded input image is unavailable")
    return FileResponse(path)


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
