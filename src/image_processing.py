"""2D X-ray image preprocessing, contour/edge extraction, and similarity metrics.

Implements:
    - Aspect-ratio-preserving resizing, intensity normalization, CLAHE, denoising.
    - Sobel gradient magnitude, Canny edge detection, morphological filtering,
      connected-component analysis, and contour extraction.
    - Resolution-normalized registration loss metrics (all formulated to MINIMIZE):
        * Distance-transform / Symmetric Chamfer distance
        * Contour-to-contour distance
        * Weighted Edge Matching Loss (length-weighted, inspired by Lu et al., 2021)
        * Gradient Correlation loss
        * Normalized Cross-Correlation (NCC) loss
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from src.config import ImageProcessingConfig

logger = logging.getLogger(__name__)


@dataclass
class ProcessedXRay:
    """Container holding preprocessed 2D radiograph outputs and extracted features."""

    original: np.ndarray  # Original loaded grayscale float32 image
    preprocessed: np.ndarray  # Resized, normalized [0, 1] float32 image
    enhanced: np.ndarray  # CLAHE contrast-enhanced [0, 1] float32
    denoised: np.ndarray  # Denoised [0, 1] float32
    grad_x: np.ndarray  # Horizontal Sobel gradient
    grad_y: np.ndarray  # Vertical Sobel gradient
    gradient_magnitude: np.ndarray  # Normalized gradient magnitude [0, 1]
    edges: np.ndarray  # Binary uint8/bool edge map
    edge_weights: np.ndarray  # Length-weighted edge importance map (WEMS weights)
    distance_transform: np.ndarray  # Euclidean distance to nearest edge (pixels)
    contours: List[np.ndarray]  # List of (K, 2) (row, col) contour arrays
    contour_points: np.ndarray  # Stacked (M, 2) contour points
    roi_box: Optional[Tuple[int, int, int, int]] = None  # (y0, x0, y1, x1)
    resize_info: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def load_grayscale_image(path: Path | str) -> np.ndarray:
    """Load an image file as a 2D float32 array."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")
    with Image.open(p) as img:
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = np.dot(arr[..., :3], [0.2989, 0.5870, 0.1140])
    return arr.astype(np.float32)


def normalize_intensity(
    image: np.ndarray,
    percentile_clip: Optional[Tuple[float, float]] = (0.5, 99.5),
) -> np.ndarray:
    """Normalize a 2D image to [0, 1] float32 with optional robust percentile clipping."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot normalize an empty image.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Image contains non-finite values.")

    if percentile_clip is not None:
        lo, hi = np.percentile(arr, percentile_clip)
        if hi > lo:
            arr = np.clip(arr, lo, hi)

    amin = float(np.min(arr))
    amax = float(np.max(arr))
    if amax - amin < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - amin) / (amax - amin)).astype(np.float32)


def resize_with_aspect_ratio(
    image: np.ndarray,
    target_size: Tuple[int, int],
    pad_value: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Resize 2D image to ``target_size=(H, W)`` while preserving aspect ratio via padding."""
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError("target_size dimensions must be positive.")

    src_h, src_w = image.shape[:2]
    scale = min(target_w / float(src_w), target_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image.astype(np.float32), (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w), float(pad_value), dtype=np.float32)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    info = {
        "original_shape": (int(src_h), int(src_w)),
        "target_shape": (target_h, target_w),
        "scale": float(scale),
        "pad_top": int(y_off),
        "pad_left": int(x_off),
        "content_shape": (int(new_h), int(new_w)),
    }
    return canvas, info


def crop_roi(
    image: np.ndarray,
    roi_box: Tuple[int, int, int, int],
) -> np.ndarray:
    """Crop image using ``roi_box = (y0, x0, y1, x1)`` with bounds validation."""
    h, w = image.shape[:2]
    y0, x0, y1, x1 = [int(v) for v in roi_box]
    y0 = max(0, min(y0, h - 1))
    x0 = max(0, min(x0, w - 1))
    y1 = max(y0 + 1, min(y1, h))
    x1 = max(x0 + 1, min(x1, w))
    return image[y0:y1, x0:x1].copy()


def estimate_knee_roi(
    image: np.ndarray,
    margin_fraction: float = 0.12,
) -> Tuple[int, int, int, int]:
    """Heuristically estimate the central knee bone ROI (y0, x0, y1, x1).

    Note:
        This is a gradient-energy heuristic for automated initialization when no
        manual ROI is provided; it does not replace anatomical landmarking.
    """
    norm = normalize_intensity(image, percentile_clip=(1.0, 99.0))
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx ** 2 + gy ** 2)
    # Suppress border artifacts
    h, w = norm.shape
    by, bx = max(1, int(0.05 * h)), max(1, int(0.05 * w))
    gmag[:by, :] = 0.0
    gmag[-by:, :] = 0.0
    gmag[:, :bx] = 0.0
    gmag[:, -bx:] = 0.0

    thresh = np.percentile(gmag, 85.0)
    ys, xs = np.where(gmag >= max(thresh, 1e-6))
    if len(ys) < 10:
        return (0, 0, h, w)

    my = int(margin_fraction * h)
    mx = int(margin_fraction * w)
    y0 = max(0, int(np.percentile(ys, 5)) - my)
    y1 = min(h, int(np.percentile(ys, 95)) + my)
    x0 = max(0, int(np.percentile(xs, 5)) - mx)
    x1 = min(w, int(np.percentile(xs, 95)) + mx)
    return (y0, x0, y1, x1)


def apply_clahe(
    image_norm: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization to a [0, 1] image."""
    u8 = np.clip(image_norm * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    out = clahe.apply(u8).astype(np.float32) / 255.0
    return out


def denoise_image(
    image_norm: np.ndarray,
    method: str = "gaussian",
    gaussian_sigma: float = 1.0,
    median_kernel_size: int = 3,
) -> np.ndarray:
    """Apply configurable spatial denoising to a [0, 1] float32 image."""
    m = method.lower()
    if m == "none":
        return image_norm.astype(np.float32).copy()
    if m == "gaussian":
        sigma = max(float(gaussian_sigma), 0.1)
        ksize = int(2 * np.ceil(2.5 * sigma) + 1)
        return cv2.GaussianBlur(image_norm.astype(np.float32), (ksize, ksize), sigmaX=sigma)
    if m == "median":
        k = int(median_kernel_size)
        if k % 2 == 0:
            k += 1
        u8 = np.clip(image_norm * 255.0, 0, 255).astype(np.uint8)
        return cv2.medianBlur(u8, k).astype(np.float32) / 255.0
    if m == "bilateral":
        return cv2.bilateralFilter(image_norm.astype(np.float32), d=5, sigmaColor=0.08, sigmaSpace=3.0)
    raise ValueError(f"Unknown denoise method '{method}'. Use 'gaussian', 'median', 'bilateral', or 'none'.")


def compute_gradients(image_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel X, Sobel Y, and normalized gradient magnitude."""
    arr = image_norm.astype(np.float32)
    gx = cv2.Sobel(arr, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(arr, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mmax = float(np.max(mag))
    if mmax > 1e-8:
        mag = mag / mmax
    return gx, gy, mag.astype(np.float32)


def extract_edges_and_contours(
    image_norm: np.ndarray,
    low_threshold: float = 0.08,
    high_threshold: float = 0.22,
    auto_thresholds: bool = True,
    morph_kernel_size: int = 3,
    min_contour_points: int = 10,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    """Extract Canny edges, length-based edge weights, filtered contours, and distance transform."""
    u8 = np.clip(image_norm * 255.0, 0, 255).astype(np.uint8)

    if auto_thresholds:
        nonzero = u8[u8 > 5]
        med = float(np.median(nonzero)) if nonzero.size > 0 else float(np.median(u8))
        lo = int(np.clip(0.55 * med, 10, 120))
        hi = int(np.clip(1.45 * med, lo + 20, 245))
    else:
        lo = int(np.clip(low_threshold * 255.0, 1, 254))
        hi = int(np.clip(high_threshold * 255.0, lo + 1, 255))

    edges = cv2.Canny(u8, threshold1=lo, threshold2=hi)

    if morph_kernel_size >= 2:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(morph_kernel_size), int(morph_kernel_size)))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)

    # Connected-component analysis to filter tiny edge fragments & compute length weights (WEMS)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((edges > 0).astype(np.uint8), connectivity=8)
    filtered_edges = np.zeros_like(edges, dtype=bool)
    edge_weights = np.zeros(edges.shape, dtype=np.float32)

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= max(3, min_contour_points // 2):
            mask = labels == lbl
            filtered_edges[mask] = True
            # Longer continuous cortical edges receive higher weight (capped log/sqrt scaling)
            edge_weights[mask] = float(np.sqrt(area))

    if float(np.max(edge_weights)) > 1e-8:
        edge_weights = edge_weights / float(np.max(edge_weights))

    # Extract ordered contours via OpenCV
    cv_contours, _ = cv2.findContours(
        (filtered_edges.astype(np.uint8) * 255),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )
    contours: List[np.ndarray] = []
    for c in cv_contours:
        pts_xy = c.reshape(-1, 2)
        if len(pts_xy) >= min_contour_points:
            # Convert from (col=x, row=y) to (row, col)
            contours.append(pts_xy[:, ::-1].astype(np.float64))

    if np.any(filtered_edges):
        dist_tf = distance_transform_edt(~filtered_edges).astype(np.float32)
    else:
        h, w = image_norm.shape
        dist_tf = np.full((h, w), float(np.hypot(h, w)), dtype=np.float32)

    return filtered_edges, edge_weights, contours, dist_tf


def preprocess_xray(
    image: np.ndarray | Path | str,
    config: Optional[ImageProcessingConfig] = None,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
    auto_roi: bool = False,
) -> ProcessedXRay:
    """Run full 2D X-ray preprocessing and contour/edge feature extraction."""
    cfg = config or ImageProcessingConfig()
    if isinstance(image, (Path, str)):
        orig = load_grayscale_image(image)
    else:
        orig = np.asarray(image, dtype=np.float32)
        if orig.ndim == 3:
            orig = np.dot(orig[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.float32)

    warnings: List[str] = []
    used_roi = roi_box
    working = orig
    if used_roi is not None:
        working = crop_roi(working, used_roi)
    elif auto_roi:
        used_roi = estimate_knee_roi(working)
        working = crop_roi(working, used_roi)
        warnings.append("Applied heuristic automatic ROI; verify bone region is not clipped.")

    norm = normalize_intensity(working, percentile_clip=(0.5, 99.5))
    resized, resize_info = resize_with_aspect_ratio(norm, cfg.target_size, pad_value=0.0)
    enhanced = apply_clahe(resized, clip_limit=cfg.clahe_clip_limit, tile_grid_size=cfg.clahe_tile_grid_size)
    denoised = denoise_image(
        enhanced,
        method=cfg.denoise_method,
        gaussian_sigma=cfg.gaussian_sigma,
        median_kernel_size=cfg.median_kernel_size,
    )
    gx, gy, gmag = compute_gradients(denoised)
    edges, edge_weights, contours, dist_tf = extract_edges_and_contours(
        denoised,
        low_threshold=cfg.canny_low_threshold,
        high_threshold=cfg.canny_high_threshold,
        auto_thresholds=cfg.canny_auto,
        morph_kernel_size=cfg.morph_kernel_size,
        min_contour_points=cfg.min_contour_points,
    )

    if len(contours) == 0:
        warnings.append(
            "No contours met min_contour_points; consider adjusting Canny thresholds or ROI."
        )

    contour_pts = (
        np.vstack(contours)
        if contours
        else np.argwhere(edges).astype(np.float64)
    )

    return ProcessedXRay(
        original=orig,
        preprocessed=resized,
        enhanced=enhanced,
        denoised=denoised,
        grad_x=gx,
        grad_y=gy,
        gradient_magnitude=gmag,
        edges=edges,
        edge_weights=edge_weights,
        distance_transform=dist_tf,
        contours=contours,
        contour_points=contour_pts,
        roi_box=used_roi,
        resize_info=resize_info,
        warnings=warnings,
    )


def extract_drr_features(
    drr_image: np.ndarray,
    low_threshold: float = 0.08,
    high_threshold: float = 0.22,
    min_contour_points: int = 8,
) -> Dict[str, Any]:
    """Extract clean edges, contours, distance transform, and gradients from a synthetic DRR."""
    norm = normalize_intensity(drr_image, percentile_clip=None)
    gx, gy, gmag = compute_gradients(norm)

    # DRRs are noise-free; thresholding gradient magnitude + Canny yields crisp bone silhouettes
    u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    edges = cv2.Canny(u8, int(low_threshold * 255), int(high_threshold * 255)) > 0
    if not np.any(edges) and float(np.max(gmag)) > 1e-5:
        edges = gmag > 0.25

    if np.any(edges):
        dist_tf = distance_transform_edt(~edges).astype(np.float32)
    else:
        h, w = norm.shape
        dist_tf = np.full((h, w), float(np.hypot(h, w)), dtype=np.float32)

    edge_pts = np.argwhere(edges).astype(np.float64)
    return {
        "norm": norm,
        "grad_x": gx,
        "grad_y": gy,
        "gradient_magnitude": gmag,
        "edges": edges,
        "distance_transform": dist_tf,
        "edge_points": edge_pts,
        "min_contour_points": min_contour_points,
    }


# ---------------------------------------------------------------------------
# Similarity & Loss Metrics (All return losses to MINIMIZE; smaller = better)
# ---------------------------------------------------------------------------


def chamfer_distance_loss(
    edges_a: np.ndarray,
    edges_b: np.ndarray,
    dist_tf_a: Optional[np.ndarray] = None,
    dist_tf_b: Optional[np.ndarray] = None,
) -> float:
    """Symmetric Chamfer distance between two binary edge maps, normalized by image diagonal."""
    if edges_a.shape != edges_b.shape:
        raise ValueError(f"Shape mismatch: {edges_a.shape} vs {edges_b.shape}.")
    h, w = edges_a.shape
    diag = float(np.hypot(h, w))

    has_a = bool(np.any(edges_a))
    has_b = bool(np.any(edges_b))
    if not has_a and not has_b:
        return 0.0
    if not has_a or not has_b:
        return 1.0

    if dist_tf_a is None:
        dist_tf_a = distance_transform_edt(~edges_a.astype(bool))
    if dist_tf_b is None:
        dist_tf_b = distance_transform_edt(~edges_b.astype(bool))

    d_a_to_b = float(np.mean(dist_tf_b[edges_a.astype(bool)]))
    d_b_to_a = float(np.mean(dist_tf_a[edges_b.astype(bool)]))
    return float(0.5 * (d_a_to_b + d_b_to_a) / max(diag, 1e-6))


def contour_to_contour_loss(
    points_a: np.ndarray,
    points_b: np.ndarray,
    image_shape: Tuple[int, int],
) -> float:
    """Normalized bidirectional contour-to-contour distance in [0, 1+]."""
    diag = float(np.hypot(image_shape[0], image_shape[1]))
    if len(points_a) == 0 and len(points_b) == 0:
        return 0.0
    if len(points_a) == 0 or len(points_b) == 0:
        return 1.0

    tree_a = cKDTree(points_a)
    tree_b = cKDTree(points_b)
    d_ab, _ = tree_b.query(points_a, k=1)
    d_ba, _ = tree_a.query(points_b, k=1)
    return float(0.5 * (np.mean(d_ab) + np.mean(d_ba)) / max(diag, 1e-6))


def distance_transform_edge_loss(
    edges_candidate: np.ndarray,
    target_dist_tf: np.ndarray,
) -> float:
    """Mean distance of candidate edge pixels to nearest target edge, normalized by diagonal."""
    if edges_candidate.shape != target_dist_tf.shape:
        raise ValueError("Candidate edges and target distance transform must share shape.")
    h, w = edges_candidate.shape
    diag = float(np.hypot(h, w))
    mask = edges_candidate.astype(bool)
    if not np.any(mask):
        return 1.0
    return float(np.mean(target_dist_tf[mask]) / max(diag, 1e-6))


def weighted_edge_matching_loss(
    target_edges: np.ndarray,
    target_edge_weights: np.ndarray,
    candidate_dist_tf: np.ndarray,
    sigma_px: float = 3.0,
) -> float:
    """Weighted Edge-Matching Loss (1 - WEMS), inspired by Lu et al. (2021).

    Emphasizes longer continuous bone contours via ``target_edge_weights`` and
    evaluates smooth Gaussian falloff over ``candidate_dist_tf``.
    Returns a loss in [0, 1] where 0 indicates exact alignment.
    """
    mask = target_edges.astype(bool)
    if not np.any(mask):
        return 1.0
    weights = target_edge_weights[mask]
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-8:
        weights = np.ones(int(np.sum(mask)), dtype=np.float32)
        w_sum = float(len(weights))

    dists = candidate_dist_tf[mask]
    scores = np.exp(-0.5 * (dists / max(float(sigma_px), 0.5)) ** 2)
    wems = float(np.sum(weights * scores) / w_sum)
    return float(np.clip(1.0 - wems, 0.0, 1.0))


def normalized_cross_correlation_loss(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute 0.5 * (1 - NCC) in [0, 1], where 0 means identical linear intensity pattern."""
    a = np.asarray(img_a, dtype=np.float64).ravel()
    b = np.asarray(img_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for NCC: {img_a.shape} vs {img_b.shape}.")
    a_c = a - np.mean(a)
    b_c = b - np.mean(b)
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom < 1e-10:
        return 1.0
    ncc = float(np.dot(a_c, b_c) / denom)
    return float(np.clip(0.5 * (1.0 - ncc), 0.0, 1.0))


def gradient_correlation_loss(
    gx_a: np.ndarray,
    gy_a: np.ndarray,
    gx_b: np.ndarray,
    gy_b: np.ndarray,
) -> float:
    """Compute directional gradient correlation loss in [0, 1] (0 = perfect correlation)."""
    lx = normalized_cross_correlation_loss(gx_a, gx_b)
    ly = normalized_cross_correlation_loss(gy_a, gy_b)
    return float(0.5 * (lx + ly))
