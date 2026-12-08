from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .residual_unet import ResidualBlock, pad_to_multiple


def _axis_coordinates(
    coarse_size: int,
    fine_size: int,
    coarse_range: tuple[float, float],
    fine_range: tuple[float, float],
) -> torch.Tensor:
    """Normalized sampling coordinates along one axis for ``grid_sample``.

    ``coarse_range`` and ``fine_range`` are the first and last cell centres, so
    the mapping is defined by the actual coordinate arrays of the prepared
    datasets rather than by a same-extent assumption. ``align_corners=True``
    then means ``-1`` is the first coarse centre and ``+1`` the last one.
    """
    if coarse_size < 2 or fine_size < 2:
        raise ValueError("coarse and fine sizes must each be at least 2")
    coarse_step = (coarse_range[1] - coarse_range[0]) / (coarse_size - 1)
    fine_step = (fine_range[1] - fine_range[0]) / (fine_size - 1)
    if coarse_step <= 0 or fine_step <= 0:
        raise ValueError("coordinate ranges must increase")
    fine = fine_range[0] + torch.arange(fine_size, dtype=torch.float64) * fine_step
    index = (fine - coarse_range[0]) / coarse_step
    return (2.0 * index / (coarse_size - 1) - 1.0).to(torch.float32)


class LearnedUpsampleUNet(nn.Module):
    """Residual U-Net that consumes the raw coarse grid and upsamples internally.

    The preprocessing stage keeps the coarse ``36 x 27`` field, so no bilinear
    regrid is applied before training or inference. ``forward`` maps the coarse
    grid to the fine ERA5 grid with a coordinate-aware sampler, then predicts a
    residual on top of that base::

        base = sample(x) + base_head(refine(encode(x)))
        output = base + body(refine(encode(x)))

    The two output heads are zero-initialized, so an untrained model reproduces
    the bilinear base exactly in normalized output space; training starts from
    the existing baseline and learns the residual.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        depth: int = 4,
        base_width: int = 64,
        coarse_size: tuple[int, int] = (36, 27),
        fine_size: tuple[int, int] = (181, 201),
        coarse_lat: tuple[float, float] = (-14.375, 29.375),
        coarse_lon: tuple[float, float] = (90.9375, 139.6875),
        fine_lat: tuple[float, float] = (-15.0, 30.0),
        fine_lon: tuple[float, float] = (90.0, 140.0),
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if out_channels != in_channels:
            raise ValueError("LearnedUpsampleUNet requires matching input and output channels")
        self.depth = depth
        self.coarse_size = (int(coarse_size[0]), int(coarse_size[1]))
        self.fine_size = (int(fine_size[0]), int(fine_size[1]))

        self.coarse_encoder = nn.Sequential(
            nn.Conv2d(in_channels, base_width, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )
        grid_y = _axis_coordinates(self.coarse_size[0], self.fine_size[0], coarse_lat, fine_lat)
        grid_x = _axis_coordinates(self.coarse_size[1], self.fine_size[1], coarse_lon, fine_lon)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        self.register_buffer(
            "sample_grid",
            torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0),
            persistent=False,
        )
        self.refine = nn.Sequential(
            ResidualBlock(base_width, base_width),
            ResidualBlock(base_width, base_width),
        )
        self.base_head = nn.Conv2d(base_width, out_channels, 1)

        widths = [base_width * 2**i for i in range(depth)]
        self.enc_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        previous = base_width
        for width in widths:
            self.enc_blocks.append(ResidualBlock(previous, width))
            self.pools.append(nn.MaxPool2d(2))
            previous = width
        self.bottleneck = ResidualBlock(previous, base_width * 2**depth)
        self.dec_ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        previous = base_width * 2**depth
        for width in reversed(widths):
            self.dec_ups.append(nn.Upsample(scale_factor=2, mode="nearest"))
            self.dec_blocks.append(ResidualBlock(previous + width, width))
            previous = width
        self.head = nn.Conv2d(previous, out_channels, 1)

        for head in (self.base_head, self.head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _sample(self, values: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return F.grid_sample(
            values,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_grid = tuple(x.shape[-2:])
        if input_grid != self.coarse_size:
            raise ValueError(
                f"expected coarse input {self.coarse_size}, got {input_grid}; "
                "set preprocessing.regrid to 'none' for this model"
            )
        grid = self.sample_grid.expand(x.shape[0], -1, -1, -1)
        base = self._sample(x, grid)
        features = self._sample(self.coarse_encoder(x), grid)
        features = self.refine(features)
        base = base + self.base_head(features)

        original_h, original_w = features.shape[-2:]
        multiple = 2**self.depth
        ph, pw = pad_to_multiple(original_h, original_w, multiple)
        residual = F.pad(features, (0, pw, 0, ph))
        skips = []
        for block, pool in zip(self.enc_blocks, self.pools):
            residual = block(residual)
            skips.append(residual)
            residual = pool(residual)
        residual = self.bottleneck(residual)
        for up, block, skip in zip(self.dec_ups, self.dec_blocks, reversed(skips)):
            residual = up(residual)
            if residual.shape[-2:] != skip.shape[-2:]:
                residual = F.interpolate(residual, size=skip.shape[-2:], mode="nearest")
            residual = block(torch.cat([residual, skip], dim=1))
        residual = self.head(residual)
        residual = residual[..., :original_h, :original_w]
        return base + residual
