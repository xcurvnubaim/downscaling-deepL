import pytest
import torch

from truss_downscaling.config import load_config
from truss_downscaling.training import GlobalSSIML1, L2Loss, _criterion


def _config(tmp_path, training_block: str = ""):
    path = tmp_path / "config.yaml"
    path.write_text(
        "run: {id: loss-test, output_root: %s}\n"
        "data:\n"
        "  input_channels: [tasmax_gcm, hurs_gcm, pr_gcm]\n"
        "  target_channels: [tasmax_era5, hurs_era5, pr_era5]\n"
        "model:\n"
        "  class_path: truss_downscaling.models.residual_unet.ResidualUNet\n"
        "  parameters: {in_channels: 3, out_channels: 3, depth: 1, base_width: 2}\n"
        "training:\n"
        "  epochs: 1\n"
        "%s"
        % (tmp_path / "runs", training_block),
        encoding="utf-8",
    )
    return load_config(path)


def test_default_loss_remains_global_ssim_l1(tmp_path):
    assert isinstance(_criterion(_config(tmp_path)), GlobalSSIML1)


def test_l2_loss_matches_mean_squared_error(tmp_path):
    criterion = _criterion(_config(tmp_path, "  loss: l2\n"))
    assert isinstance(criterion, L2Loss)
    prediction = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])
    target = torch.tensor([[[[0.0, 2.0]], [[1.0, 4.0]]]])
    expected = torch.nn.functional.mse_loss(prediction, target)
    assert criterion(prediction, target).item() == pytest.approx(expected.item())


def test_l2_loss_operates_on_the_preprocessed_pr_channel(tmp_path):
    # Preprocessing has already applied log1p to pr; the loss must not apply a
    # second transform or raw-mm/day weighting.
    criterion = _criterion(_config(tmp_path, "  loss: l2\n"))
    prediction = torch.tensor([[[[0.0]], [[0.0]], [[1.0]]]])
    target = torch.tensor([[[[0.0]], [[0.0]], [[2.0]]]])
    assert criterion(prediction, target).item() == pytest.approx(1.0 / 3.0)


def test_unknown_loss_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unsupported training.loss"):
        _criterion(_config(tmp_path, "  loss: huber\n"))
