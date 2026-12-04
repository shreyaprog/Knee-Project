"""2D, 3D, and diagnostic visualization utilities using Matplotlib and PyVista.

Supports both headless off-screen PNG export (using Matplotlib Agg and PyVista
off-screen rendering with Matplotlib fallback) and optional interactive PyVista
3D viewing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import trimesh

from src.image_processing import ProcessedXRay, extract_drr_features
from src.mesh_utils import trimesh_to_pyvista
from src.ssm import StatisticalShapeModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 2D Radiograph & DRR Visualizations
# ---------------------------------------------------------------------------


def plot_preprocessing_summary(
    processed: ProcessedXRay,
    output_path: Path | str,
    title_prefix: str = "Knee Radiograph",
) -> Path:
    """Visualize original, preprocessed, CLAHE, denoised, edges, and contours."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    panels = [
        (processed.original, "1. Original X-Ray", "gray"),
        (processed.preprocessed, "2. Resized & Normalized", "gray"),
        (processed.enhanced, "3. CLAHE Contrast Enhanced", "gray"),
        (processed.denoised, "4. Denoised Image", "gray"),
        (processed.gradient_magnitude, "5. Sobel Gradient Magnitude", "inferno"),
    ]
    for ax, (img, title, cmap) in zip(axes.ravel()[:5], panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("u (px)")
        ax.set_ylabel("v (px)")

    ax_c = axes.ravel()[5]
    ax_c.imshow(processed.denoised, cmap="gray")
    if processed.edges is not None:
        ys, xs = np.where(processed.edges)
        ax_c.scatter(xs, ys, s=1.5, c="cyan", alpha=0.75, label="Canny Edges")
    for idx, cnt in enumerate(processed.contours):
        ax_c.plot(cnt[:, 1], cnt[:, 0], color="lime", linewidth=1.0, label="Contours" if idx == 0 else None)
    ax_c.set_title("6. Extracted Edges & Contours", fontsize=10)
    ax_c.set_xlabel("u (px)")
    ax_c.set_ylabel("v (px)")
    if processed.contours or np.any(processed.edges):
        ax_c.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"{title_prefix} — 2D Preprocessing & Feature Extraction", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_registration_comparison(
    target: ProcessedXRay,
    initial_drr: np.ndarray,
    final_drr: np.ndarray,
    output_path: Path | str,
    view_name: str = "AP",
) -> Path:
    """Generate 2D visual comparison: Target vs Initial DRR vs Final DRR & Contour Overlay."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    final_feat = extract_drr_features(final_drr)
    init_feat = extract_drr_features(initial_drr)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.8))

    axes[0, 0].imshow(target.denoised, cmap="gray")
    axes[0, 0].set_title(f"{view_name}: Target X-Ray (Preprocessed)", fontsize=10)

    axes[0, 1].imshow(initial_drr, cmap="gray")
    axes[0, 1].set_title(f"{view_name}: Initial DRR (Before Opt)", fontsize=10)

    axes[0, 2].imshow(final_drr, cmap="gray")
    axes[0, 2].set_title(f"{view_name}: Final Reconstructed DRR", fontsize=10)

    # Difference map
    diff = np.abs(target.denoised.astype(np.float32) - final_feat["norm"].astype(np.float32))
    im_diff = axes[1, 0].imshow(diff, cmap="magma", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title(f"{view_name}: |Target - Final DRR| Residual", fontsize=10)
    fig.colorbar(im_diff, ax=axes[1, 0], fraction=0.046, pad=0.04)

    # Initial contour overlay
    axes[1, 1].imshow(target.denoised, cmap="gray")
    ty, tx = np.where(target.edges)
    iy, ix = np.where(init_feat["edges"])
    axes[1, 1].scatter(tx, ty, s=2.0, c="lime", alpha=0.8, label="Target Edges")
    axes[1, 1].scatter(ix, iy, s=2.0, c="red", alpha=0.75, label="Initial DRR Edges")
    axes[1, 1].set_title(f"{view_name}: Initial Edge Overlay", fontsize=10)
    axes[1, 1].legend(loc="upper right", fontsize=8)

    # Final contour overlay
    axes[1, 2].imshow(target.denoised, cmap="gray")
    fy, fx = np.where(final_feat["edges"])
    axes[1, 2].scatter(tx, ty, s=2.0, c="lime", alpha=0.8, label="Target Edges")
    axes[1, 2].scatter(fx, fy, s=2.0, c="cyan", alpha=0.8, label="Final DRR Edges")
    axes[1, 2].set_title(f"{view_name}: Final Edge Overlay", fontsize=10)
    axes[1, 2].legend(loc="upper right", fontsize=8)

    for ax in axes.ravel():
        ax.set_xlabel("u (px)")
        ax.set_ylabel("v (px)")

    fig.suptitle(f"2D-3D Registration Comparison ({view_name} View)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Diagnostic Plots (SSM Variance, Convergence, Error Distributions)
# ---------------------------------------------------------------------------


def plot_ssm_variance(
    ssm: StatisticalShapeModel,
    output_path: Path | str,
) -> Path:
    """Plot individual and cumulative PCA explained variance for an SSM."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    modes = np.arange(1, ssm.num_modes + 1)
    ind_pct = ssm.explained_variance_ratio * 100.0
    cum_pct = ssm.cumulative_variance_ratio * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax1.bar(modes, ind_pct, color="#2b6cb0", alpha=0.85, label="Individual Mode")
    ax1.set_title(f"{ssm.bone_name.capitalize()} SSM: Explained Variance per Mode")
    ax1.set_xlabel("Principal Mode Index")
    ax1.set_ylabel("Explained Variance (%)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.plot(modes, cum_pct, marker="o", color="#c53030", linewidth=2.0, label="Cumulative Variance")
    ax2.axhline(90.0, color="gray", linestyle="--", linewidth=1.0, label="90% Reference")
    ax2.axhline(95.0, color="black", linestyle=":", linewidth=1.0, label="95% Reference")
    ax2.set_ylim(0.0, 105.0)
    ax2.set_title(f"{ssm.bone_name.capitalize()} SSM: Cumulative Explained Variance")
    ax2.set_xlabel("Number of Retained Modes")
    ax2.set_ylabel("Cumulative Variance (%)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_optimization_convergence(
    history: List[Dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot total registration loss and sub-loss components across Phase 1 and Phase 2."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        raise ValueError("Cannot plot convergence for empty optimization history.")

    steps = np.arange(1, len(history) + 1)
    total = [h["total_loss"] for h in history]
    contour = [h["l_contour"] for h in history]
    edge = [h["l_edge"] for h in history]
    grad = [h["l_gradient"] for h in history]
    phases = [h["phase"] for h in history]

    split_idx = None
    for idx in range(1, len(phases)):
        if phases[idx] != phases[idx - 1]:
            split_idx = idx + 1
            break

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax1.plot(steps, total, color="#1a365d", linewidth=2.0, label="Total Loss")
    if split_idx is not None:
        ax1.axvline(split_idx, color="#d69e2e", linestyle="--", linewidth=1.5, label="Phase 1 -> Phase 2")
    ax1.set_title("Combined Registration Objective vs. Evaluation")
    ax1.set_xlabel("Function Evaluation")
    ax1.set_ylabel("Total Loss (Minimized)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.plot(steps, contour, label="L_contour", linewidth=1.5)
    ax2.plot(steps, edge, label="L_edge (1 - WEMS)", linewidth=1.5)
    ax2.plot(steps, grad, label="L_gradient", linewidth=1.5)
    if split_idx is not None:
        ax2.axvline(split_idx, color="#d69e2e", linestyle="--", linewidth=1.5, label="Phase Boundary")
    ax2.set_title("Normalized Image-Space Loss Components")
    ax2.set_xlabel("Function Evaluation")
    ax2.set_ylabel("Component Loss")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_surface_error_distribution(
    distances_by_bone: Dict[str, np.ndarray],
    output_path: Path | str,
    units: str = "mm",
) -> Path:
    """Plot histogram of point-to-surface distances for synthetic 3D validation."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for bone, dists in distances_by_bone.items():
        ax.hist(
            dists,
            bins=30,
            alpha=0.6,
            label=f"{bone.capitalize()} (mean={np.mean(dists):.2f}, RMSE={np.sqrt(np.mean(dists**2)):.2f} {units})",
        )
    ax.set_title("3D Point-to-Surface Error Distribution (Synthetic Validation)")
    ax.set_xlabel(f"Surface Distance ({units})")
    ax.set_ylabel("Sampled Surface Point Count")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 3D Mesh Visualizations (PyVista with Matplotlib Fallback)
# ---------------------------------------------------------------------------


def _render_matplotlib_3d_meshes(
    meshes_and_styles: Sequence[Tuple[trimesh.Trimesh, str, float, str]],
    output_path: Path,
    title: str,
) -> Path:
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    for mesh, color, alpha, label in meshes_and_styles:
        verts = mesh.vertices
        faces = mesh.faces
        ax.plot_trisurf(
            verts[:, 0],
            verts[:, 1],
            verts[:, 2],
            triangles=faces,
            color=color,
            alpha=alpha,
            linewidth=0.05,
            edgecolor="k",
        )
        # Dummy proxy for legend
        ax.plot([], [], [], color=color, linewidth=4, label=label)

    ax.set_xlabel("X Lateral (mm)")
    ax.set_ylabel("Y Anterior (mm)")
    ax.set_zlabel("Z Superior (mm)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_3d_meshes(
    meshes_and_styles: Sequence[Tuple[trimesh.Trimesh, str, float, str]],
    output_path: Optional[Path | str] = None,
    title: str = "3D Knee Bone Model",
    interactive: bool = False,
) -> Optional[Path]:
    """Render one or more 3D meshes with PyVista (or Matplotlib fallback if off-screen fails)."""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        out = None

    try:
        plotter = pv.Plotter(off_screen=not interactive, window_size=(960, 760))
        plotter.set_background("white")
        for mesh, color, opacity, label in meshes_and_styles:
            pv_mesh = trimesh_to_pyvista(mesh)
            plotter.add_mesh(
                pv_mesh,
                color=color,
                opacity=opacity,
                smooth_shading=True,
                label=label,
            )
        plotter.add_axes()
        plotter.add_legend()
        plotter.add_text(title, font_size=11, color="black")
        plotter.view_isometric()

        if interactive:
            plotter.show()
        elif out is not None:
            plotter.screenshot(str(out))
        plotter.close()
        return out
    except Exception as exc:
        logger.warning("PyVista 3D rendering failed (%s); using Matplotlib 3D fallback.", exc)
        if out is not None:
            return _render_matplotlib_3d_meshes(meshes_and_styles, out, title)
        return None


def plot_pca_mode_variations(
    ssm: StatisticalShapeModel,
    output_path: Path | str,
    max_modes: int = 3,
    sigma: float = 3.0,
) -> Path:
    """Visualize -sigma, mean, and +sigma deformations for the leading PCA modes."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_modes = min(int(max_modes), ssm.num_modes)

    fig = plt.figure(figsize=(12, 3.8 * n_modes))
    for m_idx in range(n_modes):
        variations = ssm.mode_variation_meshes(m_idx, sigma_levels=(-sigma, 0.0, sigma))
        for col_idx, (s_val, mesh) in enumerate(variations):
            ax = fig.add_subplot(n_modes, 3, m_idx * 3 + col_idx + 1, projection="3d")
            v = mesh.vertices
            ax.plot_trisurf(
                v[:, 0], v[:, 1], v[:, 2],
                triangles=mesh.faces,
                color="#4299e1" if s_val == 0.0 else ("#e53e3e" if s_val < 0 else "#38a169"),
                alpha=0.85,
                linewidth=0.02,
            )
            var_pct = ssm.explained_variance_ratio[m_idx] * 100.0
            ax.set_title(f"Mode {m_idx + 1} ({var_pct:.1f}%): {s_val:+.1f} std", fontsize=9)
            ax.set_xlabel("X", fontsize=7)
            ax.set_ylabel("Y", fontsize=7)
            ax.set_zlabel("Z", fontsize=7)

    fig.suptitle(f"{ssm.bone_name.capitalize()} SSM Principal Mode Variations", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out
