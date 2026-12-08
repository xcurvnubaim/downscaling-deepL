#!/usr/bin/env python3
"""Verify provenance for the M6 conservative-pr rerun.

Run after preprocessing, after training, or both. The checks are deliberately
small and read only compact metadata/checkpoint files, never the climate arrays.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from truss_downscaling.config import load_config
from truss_downscaling.preprocessing import _regrid_methods


EXPECTED_METHODS = {"tasmax": "bilinear", "hurs": "bilinear", "pr": "conservative"}
EXPECTED_SPLITS = {
    "train": ("2015-01-01", "2022-12-31"),
    "validation": ("2023-01-01", "2023-12-31"),
    "test": ("2024-01-01", "2025-12-31"),
}


def _fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def _check_splits(metadata: dict) -> None:
    dates = np.asarray(metadata["dates"], dtype="datetime64[ns]")
    with np.load(Path(metadata["_splits_path"]), allow_pickle=False) as splits:
        for name, (start, end) in EXPECTED_SPLITS.items():
            selected = dates[splits[name]]
            if len(selected) == 0:
                _fail(f"split {name} is empty")
            actual = (str(selected[0])[:10], str(selected[-1])[:10])
            if actual != (start, end):
                _fail(f"split {name} is {actual}, expected {(start, end)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/era5-to-era5-conservative-pr.yaml",
        help="path to the frozen run config",
    )
    parser.add_argument(
        "--stage",
        choices=("preprocess", "train", "all"),
        default="all",
        help="which artifacts to verify",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    methods = _regrid_methods(config)
    print("config regrid_methods:", methods)
    if methods != EXPECTED_METHODS:
        _fail(f"config methods are {methods}, expected {EXPECTED_METHODS}")

    root = config.output_root
    preprocessing = root / "preprocessing"
    norm_path = preprocessing / "normalization.json"
    metadata_path = preprocessing / "metadata.json"
    splits_path = preprocessing / "splits.npz"

    if args.stage in ("preprocess", "all"):
        for path in (norm_path, metadata_path, splits_path, preprocessing / "_SUCCESS"):
            if not path.exists():
                _fail(f"missing {path}")
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if norm.get("regrid_methods") != EXPECTED_METHODS:
            _fail(f"normalization methods are {norm.get('regrid_methods')}")
        if metadata.get("regrid_methods") != EXPECTED_METHODS:
            _fail(f"metadata methods are {metadata.get('regrid_methods')}")
        metadata["_splits_path"] = str(splits_path)
        _check_splits(metadata)
        print("preprocessing: methods and held-out splits verified")

    if args.stage in ("train", "all"):
        training = root / "training"
        checkpoint_path = training / "best.pt"
        for path in (checkpoint_path, training / "history.csv", training / "manifest.json", training / "_SUCCESS"):
            if not path.exists():
                _fail(f"missing {path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        norm = checkpoint.get("norm_stats") or {}
        if norm.get("regrid_methods") != EXPECTED_METHODS:
            _fail(f"checkpoint methods are {norm.get('regrid_methods')}")
        if checkpoint.get("checkpoint_version") != 2:
            _fail(f"checkpoint version is {checkpoint.get('checkpoint_version')}")
        print(
            "training: checkpoint verified "
            f"(epoch={checkpoint.get('epoch')}, best_val_loss={checkpoint.get('best_val_loss')})"
        )


if __name__ == "__main__":
    main()
