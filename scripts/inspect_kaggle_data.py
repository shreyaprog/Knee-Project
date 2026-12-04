"""Inspect a local Kaggle Digital Knee X-Ray Images dataset without modifying it.

Usage:
    python scripts/inspect_kaggle_data.py --data-dir data/raw/digital-knee-x-ray-images
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PipelineConfig, setup_logging
from src.kaggle_dataset import KaggleKneeDataset, KneeXRayRecord, download_kaggle_dataset


def save_preview_grid(
    records: List[KneeXRayRecord],
    output_path: Path,
    max_images: int = 16,
    seed: int = 42,
) -> Path | None:
    """Save a grid of representative X-ray images for visual dataset verification."""
    if not records:
        return None

    rng = np.random.default_rng(seed)
    n_select = min(max_images, len(records))
    indices = sorted(rng.choice(len(records), size=n_select, replace=False).tolist())
    selected = [records[i] for i in indices]

    cols = int(np.ceil(np.sqrt(n_select)))
    rows = int(np.ceil(n_select / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, rec in zip(axes_flat, selected):
        try:
            img = rec.load_image(as_grayscale=True)
            ax.imshow(img, cmap="gray")
            kl_str = f"K&L={rec.kl_grade}" if rec.kl_grade is not None else "K&L=N/A"
            exp_str = rec.annotation_expert or "expert=N/A"
            dim_str = "x".join(map(str, rec.dimensions)) if rec.dimensions else "?"
            ax.set_title(f"{rec.image_id}\n{kl_str} | {exp_str} | {dim_str}", fontsize=8)
        except Exception as exc:
            ax.text(0.5, 0.5, f"Error:\n{exc}", ha="center", va="center", fontsize=7)

    fig.suptitle(
        f"Representative Knee Radiographs ({n_select} of {len(records)} valid images)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect a local Kaggle Digital Knee X-Ray Images dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/digital-knee-x-ray-images"),
        help="Path to the extracted local dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/metrics"),
        help="Directory where JSON/CSV summaries and preview grid are saved.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Optionally attempt downloading via kagglehub or Kaggle CLI if directory is empty.",
    )
    parser.add_argument(
        "--max-grid-images",
        type=int,
        default=16,
        help="Number of representative images to show in the preview grid.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = PipelineConfig()
    setup_logging(
        level=args.log_level,
        log_file=cfg.paths.logs_dir / "inspect_kaggle_data.log",
        logger_name=None,
    )
    logger = logging.getLogger("inspect_kaggle_data")

    data_dir: Path = args.data_dir
    if args.download and (not data_dir.exists() or not any(data_dir.iterdir())):
        try:
            data_dir = download_kaggle_dataset(destination_dir=data_dir)
        except Exception as exc:
            logger.error("Optional dataset download failed: %s", exc)
            return 1

    try:
        dataset = KaggleKneeDataset(data_dir=data_dir, compute_hashes=True)
    except Exception as exc:
        logger.error("Failed to inspect dataset at '%s': %s", data_dir, exc)
        return 1

    summary = dataset.summarize()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    json_path = args.output_dir / "kaggle_dataset_summary.json"
    csv_path = args.output_dir / "kaggle_dataset_records.csv"
    grid_path = args.output_dir / "kaggle_preview_grid.png"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    df = dataset.to_dataframe()
    df.to_csv(csv_path, index=False)

    saved_grid = save_preview_grid(
        dataset.valid_records,
        output_path=grid_path,
        max_images=args.max_grid_images,
        seed=args.seed,
    )

    logger.info("Total files discovered     : %d", summary["total_files_discovered"])
    logger.info("Valid images               : %d", summary["valid_images"])
    logger.info("Invalid images             : %d", summary["invalid_images"])
    logger.info("Dimensions distribution    : %s", summary["dimensions_distribution"])
    logger.info("Bit-depth distribution     : %s", summary["bit_depth_distribution"])
    logger.info("Intensity statistics       : %s", summary["intensity_statistics"])
    logger.info("K&L distribution           : %s", summary["kl_grade_distribution"])
    logger.info("Expert annotations         : %s", summary["expert_annotation_counts"])
    logger.info("Missing K&L annotations    : %d", summary["missing_kl_annotations"])
    logger.info("Inconsistent labels        : %d", summary["inconsistent_label_count"])
    logger.info("Exact duplicate groups     : %d", summary["duplicate_summary"]["exact_duplicate_groups"])
    logger.info("Perceptual duplicate groups: %d", summary["duplicate_summary"]["perceptual_duplicate_groups"])
    logger.info("Summary JSON saved to      : %s", json_path)
    logger.info("Records CSV saved to       : %s", csv_path)
    if saved_grid:
        logger.info("Preview grid saved to  : %s", saved_grid)
    else:
        logger.warning("No valid images found; preview grid was not generated.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
