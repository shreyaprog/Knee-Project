"""Unified CLI entry point for the 3D Knee Reconstruction research prototype."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="3D Knee Bone Reconstruction Pipeline (SSM + 2D-3D DRR Registration)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "synthetic-demo",
        help="Run complete synthetic workflow: generate data -> train SSMs -> reconstruct -> evaluate.",
    )
    p_demo.add_argument("--num-samples", type=int, default=12)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--image-size", type=int, default=96)

    p_serve = sub.add_parser("serve", help="Run the upload/reconstruction FastAPI service.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    py = sys.executable
    root = Path(__file__).resolve().parent

    if args.command == "synthetic-demo":
        synth_dir = root / "data" / "synthetic"
        # Keep synthetic demo checkpoints isolated from registered anatomical SSMs.
        models_dir = synth_dir / "models"
        recon_dir = root / "outputs" / "reconstructions" / "synthetic_demo"
        eval_dir = root / "outputs" / "metrics" / "synthetic_demo"

        steps = [
            [
                py, str(root / "scripts" / "generate_synthetic_data.py"),
                "--output-dir", str(synth_dir),
                "--num-samples", str(args.num_samples),
                "--seed", str(args.seed),
                "--image-size", str(args.image_size),
            ],
            [
                py, str(root / "scripts" / "train_ssm.py"),
                "--mesh-dir", str(synth_dir / "meshes"),
                "--bone", "femur",
                "--output", str(models_dir / "femur_ssm.npz"),
                "--seed", str(args.seed),
            ],
            [
                py, str(root / "scripts" / "train_ssm.py"),
                "--mesh-dir", str(synth_dir / "meshes"),
                "--bone", "tibia",
                "--output", str(models_dir / "tibia_ssm.npz"),
                "--seed", str(args.seed),
            ],
        ]
        for cmd in steps:
            subprocess.run(cmd, check=True)

        # Pick first test sample from manifest
        import json
        with (synth_dir / "dataset_manifest.json").open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        test_samples = [s for s in manifest["samples"] if s["split"] == "test"]
        target = test_samples[0]
        sid = target["sample_id"]

        subprocess.run(
            [
                py, str(root / "scripts" / "reconstruct.py"),
                "--ap-image", target["files"]["ap_projection"],
                "--lateral-image", target["files"]["lateral_projection"],
                "--geometry-json", str(synth_dir / "metadata" / f"{sid}_meta.json"),
                "--bone", "both",
                "--femur-ssm", str(models_dir / "femur_ssm.npz"),
                "--tibia-ssm", str(models_dir / "tibia_ssm.npz"),
                "--output-dir", str(recon_dir),
            ],
            check=True,
        )
        subprocess.run(
            [
                py, str(root / "scripts" / "evaluate.py"),
                "--predicted", str(recon_dir),
                "--ground-truth", str(synth_dir / "ground_truth"),
                "--sample-id", sid,
                "--output-dir", str(eval_dir),
            ],
            check=True,
        )
        print(f"\nSynthetic demo complete! Evaluation saved to {eval_dir}")
        return 0

    if args.command == "serve":
        import uvicorn
        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
