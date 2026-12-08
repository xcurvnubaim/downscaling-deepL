#!/usr/bin/env python3
"""Upload a completed training run's best.pt as a W&B model artifact.

Training already uploads automatically when tracking.enabled is true. This
script exists for runs that finished with tracking disabled, or when the
upload failed and the local checkpoint is still intact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from truss_downscaling.training import CHECKPOINT_VERSION


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload runs/<run-id>/training/best.pt as a W&B model artifact."
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Training run directory, e.g. runs/dev-r1-baseline",
    )
    parser.add_argument("--project", default="truss-downscaling")
    parser.add_argument("--entity", default=None, help="W&B entity (default: your default entity)")
    parser.add_argument(
        "--name",
        default=None,
        help="Artifact name (default: <run-id>-model, matching training.py)",
    )
    parser.add_argument("--type", default="model")
    parser.add_argument("--aliases", nargs="+", default=["latest", "best"])
    parser.add_argument("--description", default="Best validation checkpoint from a completed downscaling training run")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    training = run_dir / "training"
    checkpoint = training / "best.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"no best.pt found in {training}")

    manifest_path = training / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    name = args.name or f"{run_dir.name}-model"

    import wandb

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        job_type="upload-artifact",
        name=f"{name}-upload",
        config={"run_id": run_dir.name},
    )
    artifact = wandb.Artifact(
        name=name,
        type=args.type,
        description=args.description,
        metadata={
            "run_id": run_dir.name,
            "best_val_loss": manifest.get("best_loss"),
            "checkpoint_version": CHECKPOINT_VERSION,
            "model_class": manifest.get("model_class"),
        },
    )
    artifact.add_file(str(checkpoint), name="best.pt")
    for extra in ("history.csv", "manifest.json"):
        if (training / extra).is_file():
            artifact.add_file(str(training / extra), name=extra)
    run.log_artifact(artifact, aliases=args.aliases)
    reference = f"{run.entity}/{args.project}/{name}:{args.aliases[0]}"
    run.summary["artifact/name"] = reference
    run.summary["artifact/status"] = "uploaded"
    run.finish()
    print(reference)


if __name__ == "__main__":
    main()
