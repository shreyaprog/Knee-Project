"""Flexible dataset loader and inspector for the Kaggle Digital Knee X-Ray Images dataset.

Important Scientific Constraint:
    The Kaggle "Digital Knee X-Ray Images" dataset contains 2D knee radiographs and
    Kellgren-Lawrence (K&L) osteoarthritis severity annotations (typically from two
    medical experts). It does NOT contain paired CT scans, 3D bone meshes,
    calibrated projection geometry, segmentation masks, or guaranteed paired AP and
    lateral views.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

logger = logging.getLogger(__name__)

STANDARD_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DICOM_EXTENSIONS = {".dcm", ".dicom"}
METADATA_EXTENSIONS = {".csv", ".xlsx", ".txt", ".json"}

# Valid Kellgren-Lawrence grades are integers 0..4 (e.g. "0", "kl_2", "0Normal", "4Severe")
KL_FOLDER_PATTERN = re.compile(
    r"^(?:kl[_-]?)?([0-4])(?:\s*[_-]?\s*(?:normal|doubtful|mild|moderate|severe))?$",
    re.IGNORECASE,
)
KL_VALUE_PATTERN = re.compile(r"\b([0-4])\b")


def _try_import_pydicom() -> Any:
    try:
        import pydicom  # type: ignore

        return pydicom
    except ImportError:
        return None


def _try_import_openpyxl() -> Any:
    try:
        import openpyxl  # type: ignore

        return openpyxl
    except ImportError:
        return None


def compute_file_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    if image.ndim == 3:
        gray = image.mean(axis=2)
    else:
        gray = image.astype(np.float64)

    gmin = float(np.min(gray))
    gmax = float(np.max(gray))
    if gmax > gmin and (gmax <= 1.0 or gmax > 255.0 or gmin < 0.0):
        u8 = (255.0 * (gray - gmin) / (gmax - gmin)).astype(np.uint8)
    else:
        u8 = np.clip(gray, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(u8)
    resized = np.asarray(pil_img.resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR), dtype=np.float64)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def _infer_bit_depth_from_pil(img: Image.Image, arr: np.ndarray) -> int:
    mode_bits = {
        "1": 1,
        "L": 8,
        "P": 8,
        "RGB": 8,
        "RGBA": 8,
        "I;16": 16,
        "I;16L": 16,
        "I;16B": 16,
        "I": 32,
        "F": 32,
    }
    if img.mode in mode_bits:
        return mode_bits[img.mode]
    if arr.dtype == np.uint8:
        return 8
    if arr.dtype == np.uint16:
        return 16
    return int(arr.dtype.itemsize * 8)


def load_radiograph_image(path: Path) -> Tuple[np.ndarray, int, Dict[str, Any]]:
    """Load an image (standard raster or optional DICOM) and return array, bit depth, and info."""
    suffix = path.suffix.lower()
    if suffix in DICOM_EXTENSIONS:
        pydicom = _try_import_pydicom()
        if pydicom is None:
            raise ImportError(
                f"Cannot read DICOM file '{path}': optional dependency 'pydicom' is not installed."
            )
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        bits = int(getattr(ds, "BitsStored", getattr(ds, "BitsAllocated", arr.dtype.itemsize * 8)))
        extra: Dict[str, Any] = {
            "patient_id": str(getattr(ds, "PatientID", "")) or None,
            "view_position": str(getattr(ds, "ViewPosition", "")) or None,
            "modality": str(getattr(ds, "Modality", "")) or None,
        }
        return arr, bits, extra

    with Image.open(path) as img:
        arr = np.asarray(img)
        bits = _infer_bit_depth_from_pil(img, arr)
        extra = {"pil_mode": img.mode, "format": img.format}
    return arr, bits, extra


@dataclass
class KneeXRayRecord:
    """Standardized representation of a single discovered knee radiograph."""

    image_path: Path
    relative_path: str
    valid: bool
    error_message: Optional[str] = None
    dimensions: Optional[Tuple[int, ...]] = None
    original_bit_depth: Optional[int] = None
    intensity_min: Optional[float] = None
    intensity_max: Optional[float] = None
    intensity_mean: Optional[float] = None
    intensity_std: Optional[float] = None
    patient_id: Optional[str] = None
    image_id: Optional[str] = None
    kl_grade: Optional[int] = None
    expert_labels: Dict[str, Any] = field(default_factory=dict)
    annotation_expert: Optional[str] = None
    view_designation: Optional[str] = None
    sha256: Optional[str] = None
    perceptual_hash: Optional[str] = None
    has_inconsistent_labels: bool = False
    metadata_complete: bool = False
    missing_fields: List[str] = field(default_factory=list)
    _cached_array: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def load_image(self, as_grayscale: bool = True) -> np.ndarray:
        """Load the radiograph as a NumPy array."""
        if self._cached_array is not None:
            arr = self._cached_array
        else:
            arr, _, _ = load_radiograph_image(self.image_path)
        if as_grayscale and arr.ndim == 3:
            # Standard luminance weights if RGB/RGBA
            arr = np.dot(arr[..., :3], [0.2989, 0.5870, 0.1140])
        return arr

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Convert record to a JSON/CSV-friendly dictionary (without pixel array)."""
        d = asdict(self)
        d.pop("_cached_array", None)
        d["image_path"] = str(self.image_path)
        d["dimensions"] = list(self.dimensions) if self.dimensions is not None else None
        d["expert_labels"] = json.dumps(self.expert_labels, sort_keys=True) if self.expert_labels else "{}"
        d["missing_fields"] = ";".join(self.missing_fields)
        return d


def download_kaggle_dataset(
    dataset_slug: str = "orvile/digital-knee-x-ray-images",
    destination_dir: Path = Path("data/raw/digital-knee-x-ray-images"),
    method: str = "auto",
) -> Path:
    """Optionally download the Kaggle dataset using kagglehub or Kaggle CLI.

    Does nothing if neither tool is needed or raises an informative RuntimeError
    if downloading fails. Local manual extraction is always preferred and supported
    without calling this function.
    """
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    if method in ("auto", "kagglehub"):
        try:
            import kagglehub  # type: ignore

            logger.info("Downloading dataset '%s' via kagglehub...", dataset_slug)
            downloaded_path = Path(kagglehub.dataset_download(dataset_slug))
            logger.info("kagglehub downloaded dataset to: %s", downloaded_path)
            return downloaded_path
        except ImportError:
            if method == "kagglehub":
                raise RuntimeError("kagglehub is not installed. Install it or download manually.")
        except Exception as exc:
            logger.warning("kagglehub download failed: %s", exc)
            if method == "kagglehub":
                raise

    if method in ("auto", "cli"):
        try:
            cmd = [
                "kaggle",
                "datasets",
                "download",
                "-d",
                dataset_slug,
                "-p",
                str(destination_dir),
                "--unzip",
            ]
            logger.info("Running Kaggle CLI: %s", " ".join(cmd))
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            return destination_dir
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Kaggle CLI ('kaggle') was not found. Please download and extract the "
                "dataset manually into data/raw/digital-knee-x-ray-images."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Kaggle CLI failed: {exc.stderr}") from exc

    raise ValueError(f"Unknown download method: {method}")


class KaggleKneeDataset:
    """Flexible recursive loader and metadata parser for local knee X-ray datasets."""

    def __init__(
        self,
        data_dir: Path | str,
        cache_images: bool = False,
        compute_hashes: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.cache_images = cache_images
        self.compute_hashes = compute_hashes
        self.records: List[KneeXRayRecord] = []
        self.metadata_files: List[Path] = []
        self.annotation_dirs: List[Path] = []
        self._metadata_index: Dict[str, List[Dict[str, Any]]] = {}

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {self.data_dir}. "
                "Download and extract the Kaggle dataset locally or specify --data-dir."
            )
        if not self.data_dir.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {self.data_dir}")

        self.scan()

    def scan(self) -> None:
        """Recursively discover images, metadata files, labels, and duplicates."""
        logger.info("Scanning dataset directory: %s", self.data_dir)
        pydicom_available = _try_import_pydicom() is not None
        allowed_img_exts = set(STANDARD_IMAGE_EXTENSIONS)
        if pydicom_available:
            allowed_img_exts |= DICOM_EXTENSIONS

        image_paths: List[Path] = []
        metadata_files: List[Path] = []
        discovered_dirs: set[Path] = set()

        for path in sorted(self.data_dir.rglob("*")):
            if path.is_dir():
                discovered_dirs.add(path)
                continue
            ext = path.suffix.lower()
            if ext in allowed_img_exts:
                image_paths.append(path)
            elif ext in DICOM_EXTENSIONS and not pydicom_available:
                logger.warning("Skipping DICOM file '%s' because pydicom is not installed.", path)
            elif ext in METADATA_EXTENSIONS:
                metadata_files.append(path)

        self.metadata_files = metadata_files
        self.annotation_dirs = self._detect_annotation_dirs(discovered_dirs)
        self._metadata_index = self._parse_companion_metadata(metadata_files)

        logger.info(
            "Discovered %d candidate image files and %d companion metadata files.",
            len(image_paths),
            len(metadata_files),
        )

        self.records = [
            self._inspect_single_image(p)
            for p in tqdm(image_paths, desc="Scanning radiographs", unit="img", disable=len(image_paths) < 50)
        ]

    def _detect_annotation_dirs(self, dirs: Iterable[Path]) -> List[Path]:
        """Detect directories that likely represent expert annotations or K&L grades."""
        ann_dirs: List[Path] = []
        keywords = ("expert", "kl", "grade", "label", "annot", "doctor", "medical")
        for d in sorted(dirs):
            name_lower = d.name.lower()
            if KL_FOLDER_PATTERN.match(d.name) or any(k in name_lower for k in keywords):
                ann_dirs.append(d)
        return ann_dirs

    def _parse_companion_metadata(self, metadata_files: Sequence[Path]) -> Dict[str, List[Dict[str, Any]]]:
        """Parse CSV, XLSX, TXT, and JSON metadata files into a lookup keyed by filename/stem."""
        index: Dict[str, List[Dict[str, Any]]] = {}

        def _add_entry(key: str, entry: Dict[str, Any]) -> None:
            k = key.strip().lower()
            if k:
                index.setdefault(k, []).append(entry)

        for mf in metadata_files:
            ext = mf.suffix.lower()
            try:
                if ext == ".csv":
                    df = pd.read_csv(mf)
                    self._index_dataframe(df, mf, _add_entry)
                elif ext == ".xlsx":
                    if _try_import_openpyxl() is None:
                        logger.warning("Skipping XLSX metadata '%s': openpyxl is not installed.", mf)
                        continue
                    df = pd.read_excel(mf)
                    self._index_dataframe(df, mf, _add_entry)
                elif ext == ".json":
                    with mf.open("r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, list):
                        df = pd.DataFrame(data)
                        self._index_dataframe(df, mf, _add_entry)
                    elif isinstance(data, dict):
                        for k, v in data.items():
                            entry = dict(v) if isinstance(v, dict) else {"value": v}
                            entry["_source_file"] = str(mf.relative_to(self.data_dir))
                            _add_entry(str(k), entry)
                elif ext == ".txt":
                    lines = mf.read_text(encoding="utf-8", errors="ignore").splitlines()
                    for line in lines:
                        parts = re.split(r"[\t,;|\s]+", line.strip())
                        if len(parts) >= 2:
                            _add_entry(
                                Path(parts[0]).name,
                                {
                                    "raw_tokens": parts[1:],
                                    "kl_candidate": parts[1],
                                    "_source_file": str(mf.relative_to(self.data_dir)),
                                },
                            )
            except Exception as exc:
                logger.warning("Failed to parse metadata file '%s': %s", mf, exc)

        return index

    def _index_dataframe(
        self,
        df: pd.DataFrame,
        source_file: Path,
        add_fn: Any,
    ) -> None:
        if df.empty:
            return
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        id_cols = [
            c
            for c in df.columns
            if any(tok in c.lower() for tok in ("file", "image", "img", "name", "id", "path"))
            and not any(bad in c.lower() for bad in ("count", "total", "summary"))
        ]
        if not id_cols:
            id_cols = [df.columns[0]]

        rel_src = str(source_file.relative_to(self.data_dir))
        for _, row in df.iterrows():
            row_dict = {col: (None if pd.isna(row[col]) else row[col]) for col in df.columns}
            row_dict["_source_file"] = rel_src
            for col in id_cols:
                val = row_dict.get(col)
                if val is not None:
                    val_str = str(val).strip()
                    add_fn(val_str, row_dict)
                    add_fn(Path(val_str).name, row_dict)
                    add_fn(Path(val_str).stem, row_dict)

    def _extract_path_annotations(self, rel_path: Path) -> Dict[str, Any]:
        """Extract expert name, K&L grade, or explicit view tag from path components."""
        parts = rel_path.parts[:-1]
        expert: Optional[str] = None
        kl_grade: Optional[int] = None
        view: Optional[str] = None

        for part in parts:
            low = part.lower()
            if any(k in low for k in ("expert", "doctor", "rater", "annotator", "medical")):
                expert = part
            m = KL_FOLDER_PATTERN.match(part.strip())
            if m:
                kl_grade = int(m.group(1))
            if low in ("ap", "anteroposterior"):
                view = "AP"
            elif low in ("lat", "lateral", "mediolateral"):
                view = "Lateral"

        return {"expert": expert, "kl_grade": kl_grade, "view": view}

    def _parse_kl_value(self, value: Any) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, (int, np.integer)):
            iv = int(value)
            return iv if 0 <= iv <= 4 else None
        if isinstance(value, float) and np.isfinite(value) and float(value).is_integer():
            iv = int(value)
            return iv if 0 <= iv <= 4 else None
        s = str(value).strip()
        m = KL_VALUE_PATTERN.search(s)
        if m:
            iv = int(m.group(1))
            return iv if 0 <= iv <= 4 else None
        return None

    def _inspect_single_image(self, path: Path) -> KneeXRayRecord:
        rel = path.relative_to(self.data_dir)
        path_info = self._extract_path_annotations(rel)

        expert_labels: Dict[str, Any] = {}
        annotation_expert = path_info["expert"]
        kl_candidates: List[int] = []
        if path_info["kl_grade"] is not None:
            kl_candidates.append(path_info["kl_grade"])
            key = annotation_expert or "folder_structure"
            expert_labels[key] = path_info["kl_grade"]

        view_designation = path_info["view"]
        patient_id: Optional[str] = None
        image_id: str = path.stem

        # Merge matching companion metadata entries without silently discarding experts
        meta_matches: List[Dict[str, Any]] = []
        for lookup_key in (str(rel).lower(), path.name.lower(), path.stem.lower()):
            if lookup_key in self._metadata_index:
                meta_matches.extend(self._metadata_index[lookup_key])

        for entry in meta_matches:
            for k, v in entry.items():
                if v is None or k == "_source_file":
                    continue
                kl = k.lower()
                if any(tok in kl for tok in ("expert", "rater", "observer", "doctor")):
                    parsed = self._parse_kl_value(v)
                    expert_labels[k] = parsed if parsed is not None else v
                    if parsed is not None:
                        kl_candidates.append(parsed)
                elif any(tok in kl for tok in ("kl", "grade", "severity", "label")):
                    parsed = self._parse_kl_value(v)
                    src_tag = entry.get("_source_file", k)
                    expert_labels[f"{src_tag}:{k}"] = parsed if parsed is not None else v
                    if parsed is not None:
                        kl_candidates.append(parsed)
                elif "patient" in kl or "subject" in kl:
                    patient_id = str(v)
                elif "view" in kl or "projection" in kl:
                    vs = str(v).strip().upper()
                    if vs in ("AP", "ANTEROPOSTERIOR"):
                        view_designation = "AP"
                    elif vs in ("LAT", "LATERAL", "MEDIOLATERAL"):
                        view_designation = "Lateral"

        # Check label consistency without silently merging discordant expert grades
        unique_kl = sorted(set(kl_candidates))
        has_inconsistent = len(unique_kl) > 1
        consensus_kl = unique_kl[0] if len(unique_kl) == 1 else None

        sha256: Optional[str] = None
        if self.compute_hashes:
            try:
                sha256 = compute_file_sha256(path)
            except OSError as exc:
                logger.warning("Failed to hash '%s': %s", path, exc)

        try:
            arr, bits, extra = load_radiograph_image(path)
            if arr.size == 0:
                raise ValueError("Loaded image has zero pixels.")
            arr_f = arr.astype(np.float64)
            dims = tuple(int(x) for x in arr.shape)
            phash = compute_dhash(arr_f) if self.compute_hashes else None

            if patient_id is None and extra.get("patient_id"):
                patient_id = str(extra["patient_id"])
            if view_designation is None and extra.get("view_position"):
                vp = str(extra["view_position"]).upper()
                if "AP" in vp:
                    view_designation = "AP"
                elif "LAT" in vp:
                    view_designation = "Lateral"

            missing_fields: List[str] = []
            if consensus_kl is None and not expert_labels:
                missing_fields.append("kl_grade")
            if annotation_expert is None and not expert_labels:
                missing_fields.append("annotation_expert")
            if view_designation is None:
                missing_fields.append("view_designation")
            if patient_id is None:
                missing_fields.append("patient_id")

            return KneeXRayRecord(
                image_path=path,
                relative_path=str(rel),
                valid=True,
                dimensions=dims,
                original_bit_depth=bits,
                intensity_min=float(np.min(arr_f)),
                intensity_max=float(np.max(arr_f)),
                intensity_mean=float(np.mean(arr_f)),
                intensity_std=float(np.std(arr_f)),
                patient_id=patient_id,
                image_id=image_id,
                kl_grade=consensus_kl,
                expert_labels=expert_labels,
                annotation_expert=annotation_expert,
                view_designation=view_designation,
                sha256=sha256,
                perceptual_hash=phash,
                has_inconsistent_labels=has_inconsistent,
                metadata_complete=len(missing_fields) == 0 and not has_inconsistent,
                missing_fields=missing_fields,
                _cached_array=arr if self.cache_images else None,
            )
        except (UnidentifiedImageError, OSError, ValueError, ImportError) as exc:
            return KneeXRayRecord(
                image_path=path,
                relative_path=str(rel),
                valid=False,
                error_message=str(exc),
                patient_id=patient_id,
                image_id=image_id,
                kl_grade=consensus_kl,
                expert_labels=expert_labels,
                annotation_expert=annotation_expert,
                view_designation=view_designation,
                sha256=sha256,
                has_inconsistent_labels=has_inconsistent,
                metadata_complete=False,
                missing_fields=["valid_image"],
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> KneeXRayRecord:
        return self.records[idx]

    @property
    def valid_records(self) -> List[KneeXRayRecord]:
        return [r for r in self.records if r.valid]

    @property
    def invalid_records(self) -> List[KneeXRayRecord]:
        return [r for r in self.records if not r.valid]

    def find_duplicates(self) -> Dict[str, List[List[str]]]:
        """Identify exact SHA-256 duplicates and near-identical perceptual hash groups."""
        exact_groups: Dict[str, List[str]] = {}
        perceptual_groups: Dict[str, List[str]] = {}
        for r in self.records:
            if r.sha256:
                exact_groups.setdefault(r.sha256, []).append(r.relative_path)
            if r.perceptual_hash:
                perceptual_groups.setdefault(r.perceptual_hash, []).append(r.relative_path)

        return {
            "exact_sha256_duplicates": [paths for paths in exact_groups.values() if len(paths) > 1],
            "perceptual_hash_duplicates": [paths for paths in perceptual_groups.values() if len(paths) > 1],
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Export per-image inspection records as a pandas DataFrame."""
        if not self.records:
            return pd.DataFrame()
        return pd.DataFrame([r.to_metadata_dict() for r in self.records])

    def summarize(self) -> Dict[str, Any]:
        """Generate a comprehensive machine-readable summary dictionary."""
        valid = self.valid_records
        invalid = self.invalid_records

        dim_counts: Dict[str, int] = {}
        bit_depth_counts: Dict[str, int] = {}
        kl_counts: Dict[str, int] = {}
        expert_counts: Dict[str, int] = {}
        view_counts: Dict[str, int] = {}

        mins: List[float] = []
        maxs: List[float] = []
        means: List[float] = []
        stds: List[float] = []

        missing_kl = 0
        inconsistent_count = 0

        for r in valid:
            dim_key = "x".join(str(d) for d in r.dimensions) if r.dimensions else "unknown"
            dim_counts[dim_key] = dim_counts.get(dim_key, 0) + 1

            bit_key = str(r.original_bit_depth) if r.original_bit_depth is not None else "unknown"
            bit_depth_counts[bit_key] = bit_depth_counts.get(bit_key, 0) + 1

            if r.intensity_min is not None:
                mins.append(r.intensity_min)
            if r.intensity_max is not None:
                maxs.append(r.intensity_max)
            if r.intensity_mean is not None:
                means.append(r.intensity_mean)
            if r.intensity_std is not None:
                stds.append(r.intensity_std)

            if r.kl_grade is not None:
                kl_key = str(r.kl_grade)
                kl_counts[kl_key] = kl_counts.get(kl_key, 0) + 1
            elif not r.expert_labels:
                missing_kl += 1

            if r.has_inconsistent_labels:
                inconsistent_count += 1

            if r.annotation_expert and r.annotation_expert not in r.expert_labels:
                expert_counts[r.annotation_expert] = expert_counts.get(r.annotation_expert, 0) + 1
            for exp_key in r.expert_labels:
                expert_counts[exp_key] = expert_counts.get(exp_key, 0) + 1

            v_key = r.view_designation or "unspecified"
            view_counts[v_key] = view_counts.get(v_key, 0) + 1

        duplicates = self.find_duplicates()

        return {
            "dataset_dir": str(self.data_dir),
            "scientific_notes": {
                "contains_3d_ground_truth": False,
                "contains_segmentation_masks": False,
                "kl_grade_meaning": "Osteoarthritis severity grade (0-4), NOT bone segmentation or 3D anatomy.",
            },
            "total_files_discovered": len(self.records),
            "valid_images": len(valid),
            "invalid_images": len(invalid),
            "invalid_file_details": [
                {"path": r.relative_path, "error": r.error_message} for r in invalid
            ],
            "companion_metadata_files": [
                str(m.relative_to(self.data_dir)) for m in self.metadata_files
            ],
            "detected_annotation_dirs": [
                str(d.relative_to(self.data_dir)) for d in self.annotation_dirs
            ],
            "dimensions_distribution": dim_counts,
            "bit_depth_distribution": bit_depth_counts,
            "intensity_statistics": {
                "global_min": float(min(mins)) if mins else None,
                "global_max": float(max(maxs)) if maxs else None,
                "mean_of_means": float(np.mean(means)) if means else None,
                "mean_of_stds": float(np.mean(stds)) if stds else None,
            },
            "kl_grade_distribution": kl_counts,
            "expert_annotation_counts": expert_counts,
            "view_designation_distribution": view_counts,
            "missing_kl_annotations": missing_kl,
            "inconsistent_label_count": inconsistent_count,
            "duplicate_summary": {
                "exact_duplicate_groups": len(duplicates["exact_sha256_duplicates"]),
                "perceptual_duplicate_groups": len(duplicates["perceptual_hash_duplicates"]),
                "details": duplicates,
            },
        }
