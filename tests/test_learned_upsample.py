import json
from pathlib import Path

import numpy as np
import pytest
import torch

from truss_downscaling import preprocessing
from truss_downscaling.config import load_config
from truss_downscaling.evaluation import run_evaluate
from truss_downscaling.inference import run_infer
from truss_downscaling.models.learned_upsample import LearnedUpsampleUNet
from truss_downscaling.preprocessing import run_preprocess
from truss_downscaling.training import run_train


def test_learned_upsample_maps_coarse_grid_to_era5_grid():
    model = LearnedUpsampleUNet(depth=2, base_width=4)
    output = model(torch.randn(2, 3, 36, 27))
    assert output.shape == (2, 3, 181, 201)
    assert torch.isfinite(output).all()


def test_learned_upsample_rejects_a_fine_grid_input():
    model = LearnedUpsampleUNet(depth=1, base_width=2)
    with pytest.raises(ValueError, match="expected coarse input"):
        model(torch.randn(1, 3, 181, 201))


def test_learned_upsample_starts_at_its_bilinear_base():
    torch.manual_seed(0)
    model = LearnedUpsampleUNet(depth=2, base_width=4).eval()
    inputs = torch.randn(1, 3, 36, 27)
    with torch.no_grad():
        output = model(inputs)
        grid = model.sample_grid.expand(inputs.shape[0], -1, -1, -1)
        base = torch.nn.functional.grid_sample(
            inputs, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
    assert torch.allclose(output, base, atol=1e-6)


def test_learned_upsample_config_loads():
    config = load_config(
        Path(__file__).parents[1] / "configs/learned-upsample.experimental.yaml"
    )
    assert config.model_class() is LearnedUpsampleUNet
    assert config.raw["preprocessing"]["regrid"] == "none"


def test_preprocessing_regrid_none_keeps_the_coarse_input(tmp_path, monkeypatch):
    x = np.ones((4, 3, 36, 27), dtype=np.float32)
    y = np.ones((4, 3, 181, 201), dtype=np.float32)
    x[1, 0, 0, 0] = np.nan
    y[2, 1, 0, 0] = np.nan
    metadata = {
        "dates": ["2015-01-01", "2015-01-02", "2015-01-03", "2015-01-04"],
        "lat": [0.0, 0.1],
        "lon": [0.0, 0.1],
        "regridding": "none",
        "input_grid": [36, 27],
        "target_grid": [181, 201],
    }
    monkeypatch.setattr(preprocessing, "_load_pair", lambda config: (x.copy(), y.copy(), metadata.copy()))

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "run: {id: coarse-smoke, output_root: %s}\n"
        "data: {input_channels: [tasmax_gcm, hurs_gcm, pr_gcm], "
        "target_channels: [tasmax_era5, hurs_era5, pr_era5]}\n"
        "periods:\n"
        "  train: [2015-01-01, 2015-01-02]\n"
        "  validation: [2015-01-03, 2015-01-03]\n"
        "  test: [2015-01-04, 2015-01-04]\n"
        "preprocessing: {precipitation_transform: log1p, regrid: none}\n"
        "model: {class_path: truss_downscaling.models.learned_upsample.LearnedUpsampleUNet, "
        "parameters: {depth: 1, base_width: 2}}\n"
        % tmp_path,
        encoding="utf-8",
    )
    config = load_config(config_path)
    stage = run_preprocess(config)

    assert np.load(stage / "X.npy").shape == (4, 3, 36, 27)
    assert np.load(stage / "Y.npy").shape == (4, 3, 181, 201)
    norm = json.loads((stage / "normalization.json").read_text(encoding="utf-8"))
    assert norm["regridding"] == "none"
    assert norm["input_grid"] == [36, 27]
    assert norm["target_grid"] == [181, 201]
    assert np.isfinite(np.load(stage / "X.npy")).all()


def _coarse_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "run: {id: coarse-smoke, output_root: %s, seed: 7}\n"
        "scenario: {climate_scenario: era5, member: era5grid}\n"
        "data:\n"
        "  input_channels: [tasmax_gcm, hurs_gcm, pr_gcm]\n"
        "  target_channels: [tasmax_era5, hurs_era5, pr_era5]\n"
        "periods:\n"
        "  train: [2015-01-01, 2015-01-02]\n"
        "  validation: [2015-01-03, 2015-01-03]\n"
        "  test: [2015-01-04, 2015-01-04]\n"
        "preprocessing: {precipitation_transform: log1p, regrid: none}\n"
        "model:\n"
        "  class_path: truss_downscaling.models.learned_upsample.LearnedUpsampleUNet\n"
        "  parameters: {in_channels: 3, out_channels: 3, depth: 1, base_width: 2}\n"
        "training:\n"
        "  epochs: 1\n"
        "  batch_size_per_device: 2\n"
        "  num_workers: 0\n"
        "  multi_gpu: false\n"
        "  device: cpu\n"
        "evaluation: {generate_plots: false, map_channel: tasmax_era5}\n"
        % tmp_path,
        encoding="utf-8",
    )
    return config_path


def test_coarse_input_pipeline_trains_and_evaluates(tmp_path, monkeypatch):
    x = np.zeros((4, 3, 36, 27), dtype=np.float32)
    y = np.zeros((4, 3, 181, 201), dtype=np.float32)
    x[:, 0] = np.arange(4, dtype=np.float32)[:, None, None]
    y[:, 0] = x[:, 0, :1, :1]
    x[:, 1] = 50
    y[:, 1] = 55
    x[:, 2] = 1
    y[:, 2] = 1.5
    metadata = {
        "dates": ["2015-01-01", "2015-01-02", "2015-01-03", "2015-01-04"],
        "lat": [0.0, 0.1],
        "lon": [0.0, 0.1],
        "regridding": "none",
        "input_grid": [36, 27],
        "target_grid": [181, 201],
    }
    monkeypatch.setattr(preprocessing, "_load_pair", lambda config: (x.copy(), y.copy(), metadata.copy()))
    config = load_config(_coarse_config(tmp_path))

    run_preprocess(config)
    run_train(config)
    evaluation = run_evaluate(config)

    assert (evaluation / "test_metrics.csv").exists()
    assert (evaluation / "bias_metrics.csv").exists()
    checkpoint = torch.load(
        config.output_root / "training" / "best.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["model_class"].endswith("LearnedUpsampleUNet")


def test_coarse_input_inference_writes_the_fine_grid(tmp_path):
    data = Path(__file__).parents[1] / "data" / "notebook-smoke"
    model = LearnedUpsampleUNet(depth=1, base_width=2)
    checkpoint = tmp_path / "best.pt"
    norm = {
        "normalization_version": 2,
        "X_mean": [0.0, 50.0, 0.0],
        "X_std": [1.0, 5.0, 1.0],
        "Y_mean": [0.0, 55.0, 0.0],
        "Y_std": [1.0, 5.0, 1.0],
        "pr_index": 2,
        "target_pr_index": 2,
        "log1p_input_applied": True,
        "log1p_target_applied": True,
        "regridding": "none",
        "input_grid": [36, 27],
        "target_grid": [181, 201],
        "edge_fill_values": [0.0, 50.0, 0.0],
    }
    torch.save(
        {"checkpoint_version": 2, "model_state": model.state_dict(), "norm_stats": norm},
        checkpoint,
    )
    config_path = tmp_path / "infer.yaml"
    config_path.write_text(
        "run: {id: coarse-infer, output_root: %s}\n"
        "scenario: {climate_scenario: era5, member: era5grid}\n"
        "data:\n"
        "  gcm_file: %s\n"
        "  target_grid_file: %s\n"
        "  checkpoint: %s\n"
        "  input_channels: [tasmax_gcm, hurs_gcm, pr_gcm]\n"
        "  target_channels: [tasmax_era5, hurs_era5, pr_era5]\n"
        "inference: {batch_size: 8, time_chunk_size: 32}\n"
        "model:\n"
        "  class_path: truss_downscaling.models.learned_upsample.LearnedUpsampleUNet\n"
        "  parameters: {in_channels: 3, out_channels: 3, depth: 1, base_width: 2}\n"
        % (tmp_path / "runs", data / "gcm_2020.nc", data / "era5_2020.nc", checkpoint),
        encoding="utf-8",
    )
    config = load_config(config_path)
    destination = run_infer(config, force=True)

    import xarray as xr

    with xr.open_dataset(destination) as output:
        assert dict(output.sizes)["time"] == 91
        assert dict(output.sizes)["lat"] == 181
        assert dict(output.sizes)["lon"] == 201
        assert set(output.data_vars) == {"tasmax", "hurs", "pr"}
