"""Unit tests for 2D X-ray preprocessing, edge/contour extraction, and similarity metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ImageProcessingConfig
from src.image_processing import (
    chamfer_distance_loss,
    contour_to_contour_loss,
    distance_transform_edge_loss,
    gradient_correlation_loss,
    normalized_cross_correlation_loss,
    preprocess_xray,
    weighted_edge_matching_loss,
)


def _make_synthetic_xray(shift_x: int = 0, shift_y: int = 0) -> np.ndarray:
    yy, xx = np.mgrid[0:96, 0:96]
    img = np.full((96, 96), 40.0, dtype=np.float32)
    mask = ((xx - (48 + shift_x)) / 14.0) ** 2 + ((yy - (48 + shift_y)) / 26.0) ** 2 <= 1.0
    img[mask] = 200.0
    return img


def test_preprocess_xray_pipeline() -> None:
    raw = _make_synthetic_xray()
    rng = np.random.default_rng(42)
    noisy = np.clip(raw + rng.normal(0.0, 5.0, size=raw.shape), 0, 255).astype(np.float32)

    cfg = ImageProcessingConfig(target_size=(80, 80), denoise_method="gaussian")
    res = preprocess_xray(noisy, config=cfg)

    assert res.preprocessed.shape == (80, 80)
    assert res.enhanced.shape == (80, 80)
    assert res.denoised.shape == (80, 80)
    assert 0.0 <= float(res.preprocessed.min()) <= float(res.preprocessed.max()) <= 1.0
    assert np.any(res.edges)
    assert len(res.contours) >= 1
    assert res.distance_transform.shape == (80, 80)


def test_similarity_metrics_monotonic_with_misalignment() -> None:
    cfg = ImageProcessingConfig(target_size=(64, 64), canny_auto=True)
    ref = preprocess_xray(_make_synthetic_xray(0, 0), config=cfg)
    small_shift = preprocess_xray(_make_synthetic_xray(3, 2), config=cfg)
    large_shift = preprocess_xray(_make_synthetic_xray(16, 12), config=cfg)

    # Identical images -> near-zero loss
    assert chamfer_distance_loss(ref.edges, ref.edges, ref.distance_transform, ref.distance_transform) == 0.0
    assert normalized_cross_correlation_loss(ref.denoised, ref.denoised) < 1e-6
    assert gradient_correlation_loss(ref.grad_x, ref.grad_y, ref.grad_x, ref.grad_y) < 1e-6

    # Small shift should have strictly lower loss than large shift across metrics
    c_small = chamfer_distance_loss(ref.edges, small_shift.edges, ref.distance_transform, small_shift.distance_transform)
    c_large = chamfer_distance_loss(ref.edges, large_shift.edges, ref.distance_transform, large_shift.distance_transform)
    assert c_small < c_large

    dt_small = distance_transform_edge_loss(small_shift.edges, ref.distance_transform)
    dt_large = distance_transform_edge_loss(large_shift.edges, ref.distance_transform)
    assert dt_small < dt_large

    w_small = weighted_edge_matching_loss(ref.edges, ref.edge_weights, small_shift.distance_transform)
    w_large = weighted_edge_matching_loss(ref.edges, ref.edge_weights, large_shift.distance_transform)
    assert w_small < w_large

    cc_small = contour_to_contour_loss(ref.contour_points, small_shift.contour_points, ref.denoised.shape)
    cc_large = contour_to_contour_loss(ref.contour_points, large_shift.contour_points, ref.denoised.shape)
    assert cc_small < cc_large

    g_small = gradient_correlation_loss(ref.grad_x, ref.grad_y, small_shift.grad_x, small_shift.grad_y)
    g_large = gradient_correlation_loss(ref.grad_x, ref.grad_y, large_shift.grad_x, large_shift.grad_y)
    assert g_small < g_large
