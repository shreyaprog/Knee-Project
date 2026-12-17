# 3D Knee Bone Reconstruction from 2D X-Rays using Statistical Shape Modeling and 2D–3D Registration

A modular Python research prototype for subject-specific 3D femur and tibia reconstruction from planar knee radiographs (AP and optional Lateral views), combining Statistical Shape Modeling (SSM), Generalized Procrustes Analysis (GPA), Principal Component Analysis (PCA), ray-casting Digitally Reconstructed Radiographs (DRRs), and two-phase coarse-to-fine 2D–3D registration.

> **Research & Educational Disclaimer:** This software is a baseline research and educational prototype. Procedural meshes are synthetic geometric approximations, and the Kaggle *Digital Knee X-Ray Images* dataset does **not** contain paired 3D CT ground truth or calibrated imaging geometry. This system is **not** a clinically validated diagnostic or surgical-planning tool.

## Local web application

On Windows, use the one-command launcher described in **Start locally on Windows** below. It prepares dependencies and missing local SSM assets, then starts the API and the `web/` frontend.

---

## 1. Project Overview & Research Motivation

## KneeVision 3D local web application

The repository now includes a React + TypeScript/Vite research dashboard and a FastAPI adapter around the existing CLI pipeline. The adapter calls `scripts/reconstruct.py`; it does not replace the mathematical implementation.

### Integration map

| Application feature | Existing implementation / adapter |
| --- | --- |
| X-ray loading and preprocessing | `src/image_processing.py` (`load_grayscale_image`, `preprocess_xray`), invoked by `scripts/reconstruct.py` |
| Trained SSM loading | `src/ssm.py` (`StatisticalShapeModel.load`), models in `data/models/` |
| 2D–3D registration and DRR | `src/reconstruction.py` (`KneeReconstructor.reconstruct`), `src/drr.py` |
| Mesh outputs and export | `src/mesh_utils.py` (`save_mesh`); CLI writes STL; API exports matching PLY |
| Geometric summaries | `src/evaluation.py` (`compute_geometric_measurements`) |
| API/jobs/downloads/PDF | `api.py`; subprocess adapter, job status, session history, generated report |
| Interactive mesh viewer | `web/src/App.tsx`; Three.js STLLoader via React Three Fiber |

### Start locally on Windows

Install Python 3.11 and Node.js (npm), then from the repository root in CMD or PowerShell run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_kneevision.ps1
```

The launcher reuses an active/project Python environment or creates `.kneevision-venv`, installs `requirements.txt` and frontend dependencies, then starts the local API and Vite server and opens `http://127.0.0.1:5173`. To launch the services manually in separate terminals:

If either local SSM file is missing, the launcher finalizes the tracked coordinate-PCA candidate. If the processed coordinate files are missing too, it regenerates them from the registered source dataset at `data/raw/anatomical_variation/`. It does not download the dataset; restore it from its authorized source first. Model recovery can take several minutes and does not repair or modify the source meshes.

```powershell
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
cd web
npm install
npm run dev
```

API documentation is available at `http://127.0.0.1:8000/docs`. Uploaded images are retained under `outputs/web_uploads/`; reconstruction artifacts are stored in `outputs/reconstructions/<session-id>/`. The dashboard reports only sessions found in this directory.

The experimental web workflow accepts one PNG, JPG/JPEG, or TIFF AP or lateral image per fit; submitting both views is rejected because this route has no calibrated multi-view geometry. DICOM is not exposed by the web adapter. The workflow applies automatic ROI preprocessing and fits SSM candidates to heuristic image evidence. Optimization runs in a background job; status changes to complete only after meshes and fit diagnostics are written. STL geometry comes from the fitted SSM parameters; the Three.js viewer does not use stock models. The fitted geometry is in unknown model-native units, and its single-view pose is underconstrained. Any depth shift used to clear a detected femur–tibia collision is an estimate, not anatomical validation. Existing SSM files and procedural reference meshes are research/synthetic artifacts; consult their training provenance before interpreting output as population-derived. The physical reconstruction route remains unavailable unless model coordinates and calibrated camera geometry are verified. Geometric summaries are not validated anatomical measurements, and the software is not for clinical use.

The existing pytest suite remains the project's regression suite. The local `.venv` checked while integrating this web layer is broken because its configured Python 3.11 base installation is absent; the launcher therefore creates an isolated `.kneevision-venv` instead of modifying or deleting `.venv`.

CT and MRI provide high-resolution 3D bone morphology for orthopedic planning and biomechanical modeling, but they incur higher radiation dose, cost, and limited availability compared with standard planar X-rays. Reconstructing patient-specific 3D bone geometry from one or two planar radiographs is an ill-posed inverse problem that can be regularized using a **3D Statistical Shape Model (SSM)** learned from a population of 3D bone meshes.

### Reference Literature

This baseline implementation is methodologically inspired by:

1. **Nolte, D., Xie, S., & Bull, A. M. J. (2023).** *3D shape reconstruction of the femur from planar X-ray images using statistical shape and appearance models.* BioMedical Engineering OnLine, 22, 26. DOI: [10.1186/s12938-023-01093-z](https://doi.org/10.1186/s12938-023-01093-z)
   - Demonstrates bounded L-BFGS-B optimization of PCA shape modes and 3D pose against AP and AP+ML planar projections using contour distance and image-intensity/gradient similarity metrics.
2. **Lu, T.-W. et al. (2021).** *Three-Dimensional Subject-Specific Knee Shape Reconstruction with Asynchronous Fluoroscopy Images Using Statistical Shape Modeling.* Frontiers in Bioengineering and Biotechnology, 9, 736420. DOI: [10.3389/fbioe.2021.736420](https://doi.org/10.3389/fbioe.2021.736420)
   - Introduces a two-phase optimization framework for femur and tibia SSM reconstruction using a **Weighted Edge-Matching Score (WEMS)** that emphasizes longer continuous cortical bone edges alongside multi-view contour refinement.

---

## 2. Pipeline Architecture

```text
3D Training Meshes (CT-derived or Synthetic Reference)
   │
   ▼
[1. Mesh Cleaning & Non-Rigid Correspondence (ICP + TPS/RBF or CPD)]
   │
   ▼
[2. Generalized Procrustes Analysis (GPA)] ──► Rigid / Optional Scale Alignment
   │
   ▼
[3. PCA-Based SSM (Femur & Tibia Separately)] ──► m(b) = m̄ + Φb, |b_i| ≤ 3√λ_i
   │
   ▼
[4. Candidate 3D Posed Bone(s)] ──► Surface Voxelization ──► [5. Ray-Cast DRR (Beer–Lambert)]
                                                                       │
   ┌───────────────────────────────────────────────────────────────────┘
   ▼
[6. Two-Phase 2D–3D Registration (L-BFGS-B)] ◄── [Target 2D X-Ray(s): Preprocessing, CLAHE, Edges]
   │                                                      ▲
   │                                                      │
   ▼                                          Real Kaggle X-Ray Workflow (Workflow B)
[7. Optimized 3D Femur / Tibia Meshes]        OR Synthetic Calibrated Projections (Workflow A)
   │
   ├──► Workflow A (Synthetic / Ground Truth): 3D Surface RMSE, Hausdorff, Morphometrics + 2D Metrics
   └──► Workflow B (Real Kaggle X-Ray): 2D Contour/Edge/Gradient Alignment + Convergence + Morphometrics
```

---

## 3. Mathematical & Algorithmic Methodology

### 3.1 Coordinate System Convention
- **World / Anatomical Frame (Right-Handed, mm):**
  - `+X`: Lateral (Right) / `-X`: Medial (Left)
  - `+Y`: Anterior / `-Y`: Posterior
  - `+Z`: Superior (Proximal) / `-Z`: Inferior (Distal)
- **Transform Order:** `p_world = R @ (scale * p_local) + t`, using `xyz` Euler angles in degrees (`scipy.spatial.transform.Rotation`).
- **Image Coordinates:** Origin `(row=0, col=0)` at top-left; `col (u)` increases left-to-right, `row (v)` increases top-to-bottom (`+Z` superior points toward `row=0`).

### 3.2 Statistical Shape Modeling (GPA + PCA)
1. **Correspondence (`src/ssm.py`):** Selects a medoid reference mesh, cleans topology, initializes via rigid ICP, and deforms the reference surface onto each training specimen using multi-scale Thin-Plate-Spline RBF interpolation (`scipy.interpolate.RBFInterpolator`) or optional `pycpd`. Correspondence residuals are logged and checked against error thresholds.
2. **Generalized Procrustes Analysis (GPA):** Iteratively aligns corresponded shapes to their evolving mean via Kabsch SVD alignment. Scale normalization is **off by default** (`gpa_normalize_scale=False`) so true anatomical bone size remains modeled as a shape mode, and can be enabled via `--normalize-scale`.
3. **PCA Decomposition:** Economy SVD is applied to centered shape vectors `x = [x1, y1, z1, ..., xN, yN, zN]`, yielding mean `m̄`, orthonormal modes `Φ`, and eigenvalues `λ_i`. Synthesized shapes satisfy `m(b) = m̄ + Φb` with bounds `-3√λ_i ≤ b_i ≤ +3√λ_i`. Femur and tibia models are trained independently and stored safely in compressed `.npz` format (`allow_pickle=False`).

### 3.3 Digitally Reconstructed Radiographs & Projection Geometry
- **Camera Model (`src/drr.py`):** Configurable cone-beam (`perspective`) or `parallel` geometry defined by X-ray source position, detector plane center/basis, source-to-detector distance (SID), source-to-isocenter distance (SOD), pixel spacing, and image resolution.
- **Ray-Casting & Attenuation:** Closed meshes are rasterized via VTK scanline stenciling (`vtkPolyDataToImageStencil`) onto a 3D grid with configurable **synthetic** attenuation `μ` (explicitly NOT clinical Hounsfield units). Active rays intersecting the volume AABB are trilinearly sampled and integrated to evaluate the Beer–Lambert model `I = I_0 exp(-∫ μ(s) ds)`.

### 3.4 2D Image Processing & Similarity Metrics
- **Preprocessing (`src/image_processing.py`):** Aspect-ratio-preserving resizing, robust percentile normalization, CLAHE contrast enhancement, Gaussian/median/bilateral denoising, Sobel directional gradients, Canny edge extraction with connected-component length filtering, and Euclidean distance transforms.
- **Metrics (all normalized for minimization):**
  - Distance-transform / Symmetric Chamfer edge distance (`L_contour`)
  - Length-weighted Edge Matching Loss `1 - WEMS` (`L_edge`, inspired by Lu et al., 2021)
  - Directional Gradient Correlation loss (`L_gradient`, inspired by Nolte et al., 2023)
  - Standardized PCA prior (`L_shape`) and weak pose prior (`L_pose`)

### 3.5 Two-Phase Coarse-to-Fine Optimization
- **Phase 1 (Coarse):** Optimizes 6-DOF pose per bone plus leading PCA modes (default 3) using lower-resolution DRRs (`64×64`), coarser voxels, and smoothed edge fields for a broad capture basin using bounded `L-BFGS-B`.
- **Phase 2 (Fine):** Initializes from Phase 1, unlocks additional PCA modes (default up to 8), increases DRR resolution (`96×96`), and emphasizes fine contour and gradient correlation alignment.

---

## 4. Dataset Integration & Limitations (`Digital Knee X-Ray Images`)

Dataset: [Kaggle Digital Knee X-Ray Images (`orvile/digital-knee-x-ray-images`)](https://www.kaggle.com/datasets/orvile/digital-knee-x-ray-images) (~1,650 8-bit grayscale knee radiographs with Kellgren–Lawrence osteoarthritis annotations from two medical experts).

**Critical Dataset Constraints:**
- Contains **2D radiographs and K&L osteoarthritis grades (0–4) only**.
- Does **NOT** contain paired CT scans, 3D bone meshes, segmentation masks, calibrated SID/pixel-spacing metadata, or guaranteed paired AP + Lateral views.
- `src/kaggle_dataset.py` recursively discovers images (PNG, JPG, TIFF, BMP, optional DICOM) and companion metadata (CSV, XLSX, TXT, JSON), preserves separate expert annotations, flags discordant/missing labels, detects SHA-256 and perceptual dHash duplicates, and **never fabricates view labels or 3D ground truth**.

---

## 5. Two Independent Evaluation Workflows

| Aspect | Workflow A: Synthetic / Reference 3D Validation | Workflow B: Real Kaggle X-Ray Reconstruction |
| :--- | :--- | :--- |
| **Inputs** | Held-out 3D bone meshes + simulated calibrated AP/Lateral projections | Real 2D radiograph(s) from Kaggle dataset |
| **Ground Truth** | Known 3D femur/tibia meshes, poses, and projection geometry | None (only optional K&L grade metadata) |
| **Reported Metrics** | 3D Point-to-Triangle Surface RMSE, Mean, Median, Max, Hausdorff, Chamfer, Morphometrics, 2D Alignment | 2D Projection Similarity (Chamfer, Edge Overlap F1, WEMS, Gradient Correlation, NCC), Convergence, Morphometrics |
| **Limitations** | Procedural shapes approximate real bone anatomy | Single-view AP-only is underconstrained; geometry is uncalibrated/assumed |

---

## 6. Installation (Windows & Linux)

Python **3.10 or 3.11** is recommended (tested on Python 3.11.9).

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
# Optional dependencies (SimpleITK, pydicom, openpyxl, pycpd, kagglehub):
# pip install -r requirements-optional.txt
```

### Linux / macOS
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 7. Directory Structure

```text
Knee project/
├── data/
│   ├── raw/digital-knee-x-ray-images/   # Extracted Kaggle dataset (unmodified)
│   ├── synthetic/                       # Generated meshes, volumes, AP/Lat DRRs, GT, metadata
│   ├── processed/
│   └── models/                          # Trained femur_ssm.npz & tibia_ssm.npz
├── src/
│   ├── __init__.py
│   ├── config.py                        # Centralized dataclasses & logging
│   ├── kaggle_dataset.py                # Recursive Kaggle loader, duplicate & expert label parser
│   ├── mesh_utils.py                    # Mesh I/O, cleaning, ICP, Kabsch, VTK voxelization
│   ├── synthetic_anatomy.py             # Procedural femur & tibia approximations
│   ├── ssm.py                           # Non-rigid correspondence, GPA, SVD-PCA, NPZ persistence
│   ├── drr.py                           # Cone-beam / parallel geometry & CPU ray-casting DRR
│   ├── image_processing.py              # Preprocessing, CLAHE, Canny/contours, WEMS/GC/Chamfer
│   ├── reconstruction.py                # Two-phase L-BFGS-B 2D-3D registration engine
│   ├── evaluation.py                    # 3D point-to-triangle metrics & 2D projection metrics
│   └── visualization.py                 # Matplotlib 2D/diagnostic plots & PyVista 3D rendering
├── scripts/
│   ├── inspect_kaggle_data.py
│   ├── generate_synthetic_data.py
│   ├── train_ssm.py
│   ├── reconstruct.py
│   └── evaluate.py
├── tests/
│   ├── test_dataset.py
│   ├── test_mesh_utils.py
│   ├── test_ssm.py
│   ├── test_drr.py
│   ├── test_image_processing.py
│   ├── test_reconstruction.py
│   └── test_end_to_end.py
├── outputs/
│   ├── reconstructions/
│   ├── visualizations/
│   ├── metrics/
│   └── logs/
├── main.py
├── requirements.txt
├── requirements-optional.txt
└── README.md
```

---

## 8. CLI Usage & Expected Outputs

### 1. Inspect Kaggle Dataset (Read-Only)
```bash
python scripts/inspect_kaggle_data.py --data-dir data/raw/digital-knee-x-ray-images
```
**Outputs:** `outputs/metrics/kaggle_dataset_summary.json`, `kaggle_dataset_records.csv`, `kaggle_preview_grid.png`.

### 2. Generate Synthetic Training & Validation Data
```bash
python scripts/generate_synthetic_data.py --output-dir data/synthetic --num-samples 30 --seed 42
```
*(Optional: supply CT-derived meshes via `--femur-ref path/to/femur.stl --tibia-ref path/to/tibia.stl`.)*  
**Outputs:** `data/synthetic/{meshes,volumes,projections,ground_truth,metadata}` and `dataset_manifest.json` with independent train/test splits.

### 3. Train Femur and Tibia SSMs
```bash
python scripts/train_ssm.py --mesh-dir data/synthetic/meshes --bone femur --output data/models/femur_ssm.npz
python scripts/train_ssm.py --mesh-dir data/synthetic/meshes --bone tibia --output data/models/tibia_ssm.npz
```
**Outputs:** `data/models/{femur,tibia}_ssm.npz` plus variance plots, PCA mode plots, and correspondence diagnostics in `outputs/visualizations/`.

### 3a. Finalize the cached anatomical coordinate-only SSMs
The registered anatomical meshes contain subject-specific zero-area triangles. Do not merge nodes or remove faces to bypass the geometry gate. To export the original coordinate/topology datasets and validate the cached PCA candidates:
```bash
python scripts/prepare_anatomical_ssm.py --stage coordinate-data
python scripts/finalize_anatomical_ssm.py
```
This preserves the source meshes and their topology. The resulting models are for coordinate-only research; physical X-ray reconstruction remains blocked until the registered coordinate units and axes are verified.

### 4. Reconstruct 3D Knee Geometry
**Workflow A (Synthetic Bi-Planar Calibrated Validation):**
```bash
python scripts/reconstruct.py \
    --ap-image data/synthetic/projections/ap/sample_024_ap.png \
    --lateral-image data/synthetic/projections/lateral/sample_024_lateral.png \
    --geometry-json data/synthetic/metadata/sample_024_meta.json \
    --bone both \
    --femur-ssm data/models/femur_ssm.npz \
    --tibia-ssm data/models/tibia_ssm.npz \
    --output-dir outputs/reconstructions/sample_024
```
**Workflow B (Real Kaggle AP-Only X-Ray):**
```bash
python scripts/reconstruct.py \
    --image data/raw/digital-knee-x-ray-images/example_knee.png \
    --bone both \
    --femur-ssm data/models/femur_ssm.npz \
    --tibia-ssm data/models/tibia_ssm.npz \
    --auto-roi \
    --output-dir outputs/reconstructions/real_example
```
**Outputs:** Reconstructed `.stl` meshes, rendered DRRs, `optimization_history.{csv,json}`, `convergence_curve.png`, `preprocessing_*.png`, `comparison_*.png`, `reconstructed_3d_knee.png`, and `reconstruction_metadata.json`.

### 5. Evaluate Reconstruction
```bash
# Workflow A (with 3D ground truth):
python scripts/evaluate.py --predicted outputs/reconstructions/sample_024 --ground-truth data/synthetic/ground_truth --sample-id sample_024 --output-dir outputs/metrics/sample_024

# Workflow B (real X-ray, no 3D ground truth):
python scripts/evaluate.py --predicted outputs/reconstructions/real_example --output-dir outputs/metrics/real_example
```

### 6. Quick End-to-End Synthetic Demo & Tests
```bash
python main.py synthetic-demo --num-samples 12 --seed 42
pytest -v
```

---

## 9. Troubleshooting, Known Limitations & Future Extensions

- **Troubleshooting:**
  - *Headless PyVista Screenshot Errors:* `src/visualization.py` automatically falls back to Matplotlib 3D surface plots if an OpenGL context is unavailable.
  - *Slow DRR Rendering:* Adjust `phase1_drr_size` / `phase2_drr_size` and `voxel_spacing_mm` in `src/config.py`.
  - *Missing Kaggle Dataset:* Download manually from Kaggle and extract into `data/raw/digital-knee-x-ray-images/` (or pass `--download` if `kagglehub` / Kaggle CLI credentials are configured).
- **Known Limitations:**
  - Procedural bone meshes approximate distal femur / proximal tibia morphology for software verification; clinical accuracy requires training the SSM on segmented CT bone meshes.
  - Real Kaggle X-rays lack calibrated SID/pixel spacing and paired lateral views; AP-only 2D–3D registration is underconstrained in depth and out-of-plane rotation.
  - Pure Canny edge extraction on noisy clinical radiographs can include patella, fibula, soft-tissue, or osteophyte edges; `--auto-roi` or manual cropping helps mitigate background clutter.
- **Future Extensions (Beyond Baseline Scope):**
  - Training SSM + Statistical Appearance Models (SSAM) from multi-center CT bone segmentations with internal cortical/trabecular Hounsfield distributions.
  - Differentiable PyTorch/CUDA DRR rendering with landmark-guided automatic initialization or deep-learning bone contour segmentation.
