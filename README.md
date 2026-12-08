# Weather-field downscaling with deep learning

This project provides a config-driven, staged deep-learning pipeline for
statistical downscaling of daily meteorological fields over Southeast Asia.
The current pipeline maps UKESM1 `tasmax`, `hurs`, and `pr` fields from a
`36 × 27` low-resolution grid to the native ERA5 `181 × 201` grid using a
Residual U-Net.

The stages are independent: a failed training run can reuse completed
preprocessing artifacts, and training can resume from `last.pt`.

## Environment

Python 3.12 is the supported baseline. For preprocessing and inference, use
the conda-forge environment because xESMF depends on ESMPy, which is not
available from PyPI:

On Linux, install Mamba through Miniforge:

```bash
cd /tmp
curl -L -O \
  "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
bash Miniforge3-Linux-x86_64.sh
~/miniforge3/bin/conda init bash
source ~/miniforge3/etc/profile.d/conda.sh
mamba --version
```

For a non-interactive shell or script, use the batch installer instead. This
automatically accepts the license and avoids stopping at the license prompt:

```bash
bash Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
"$HOME/miniforge3/bin/mamba" --version
```

Then create the project environment:

```bash
cd /home/xcurv/work/downscaling-deepL
mamba env create -f environment.yml
mamba activate truss-xesmf
python -m pip install -e ".[test,tracking]"
```

Verify the xESMF installation:

```bash
python -c "import xesmf, ESMF; print('xESMF OK:', xesmf.__version__)"
```

Conda can be used instead of mamba:

```bash
conda env create -f environment.yml
conda activate truss-xesmf
python -m pip install -e ".[test,tracking]"
```

For tests or code paths that do not regrid data, a regular Python virtual
environment with `python -m pip install -e ".[test]"` is sufficient. The
preprocessing and inference commands require the conda-forge xESMF
environment. Diagnostic maps are included in `environment.yml`; W&B tracking
is optional and enabled with `tracking.enabled: true`.

Install a CUDA-enabled PyTorch build separately using the command appropriate
for the target CUDA runtime. The project does not pin a machine-specific CUDA
wheel.

The package pins PyTorch's public version to `2.11.0`. For a CUDA 12.8 driver,
install the matching local build before the editable project install:

```bash
python -m pip install "torch==2.11.0+cu128" \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[test,tracking]"
```

## Configuration

Copy an example configuration and set the local NetCDF paths:

```bash
cp configs/development.example.yaml configs/development.yaml
```

The model is selected by import path, for example:

```yaml
model:
  class_path: truss_downscaling.models.residual_unet.ResidualUNet
```

## Pipeline

Run stages independently:

```bash
truss-downscale preprocess --config configs/development.yaml
truss-downscale train --config configs/development.yaml
truss-downscale evaluate --config configs/development.yaml
```

Or run the complete development sequence:

```bash
truss-downscale run --config configs/development.yaml
```

Training resumes from `runs/<run-id>/training/last.pt`. Use `--restart` to
start from new weights, or `--force` to rerun a completed stage.

The development configuration follows the UKESM1/ERA5 log1p notebook: it uses
300 epochs, AdamW with cosine annealing, the global SSIM-plus-L1 loss, bilinear
xESMF regridding, and `log1p` precipitation transforms on both inputs and
targets. Enable `tracking.enabled` to send live batch loss, epoch metrics,
timing, throughput, and execution metadata to Weights & Biases. CSV artifacts
and a timestamped `training.log` are always written locally.

Configure tracking and completed-run checkpoint publishing with:

```yaml
tracking:
  enabled: true
  project: truss-downscaling
  run_name: dev-log1p
  log_every_n_steps: 10
  artifacts:
    enabled: true
    type: model
    aliases: [latest, best]
```

Install the tracking extra and authenticate once with `wandb login`. During
training, W&B receives batch and epoch metrics. After successful completion,
`best.pt`, `history.csv`, and the training manifest are published as a W&B
model artifact named `<run-id>-model`. Set `tracking.artifacts.name` to use a
custom artifact name. Artifact upload failures do not remove or invalidate the
local checkpoint.

For future inference, use a production checkpoint:

```bash
truss-downscale infer --config configs/inference.example.yaml
```

The input NetCDF and a W&B checkpoint artifact can be supplied without editing
the configuration:

```bash
truss-downscale infer --config configs/inference.example.yaml \
  --input-file data/UKESM1_future.nc \
  --artifact ENTITY/truss-downscaling/production-r1-model:best
```

Artifacts are downloaded under `artifacts/` by default. Use `--artifact-dir`
to select another location. W&B authentication and the `tracking` extra are
required for artifact downloads.

Use `--checkpoint` instead when `best.pt` is already available locally:

```bash
truss-downscale infer --config configs/inference.example.yaml \
  --input-file data/UKESM1_future.nc \
  --checkpoint artifact/dev-r1-baseline-model/best.pt \
  --force
```

The output filename comes from `scenario.climate_scenario` and
`scenario.member` in the configuration, not from the input filename. Every
invocation creates a UTC timestamped version under
`runs/<run-id>/inference/<timestamp>/` and prints the resulting NetCDF path.
Each version also records the exact input, target grid, and checkpoint in its
manifest.

Long time series are regridded, predicted, and written incrementally. Control
CPU RAM independently from the GPU batch size with:

```yaml
inference:
  device: cuda
  batch_size: 1
  time_chunk_size: 32
  cpu_workers: 1
  preload_source: true
  prefetch_chunks: 3
```

Reduce `time_chunk_size` if the process is terminated by the operating
system's out-of-memory killer. Inference prefetches the next regridded chunk
while the GPU predicts and writes the current chunk. `cpu_workers` controls the
isolated xESMF preparation processes and is capped at three. The default is
`1` because parallel channel regridding can be slower on compressed NetCDF or
shared storage; benchmark `2` and `3` for the target machine.

`preload_source` loads the low-resolution variables into each regridding
worker once, avoiding repeated compressed NetCDF reads. `prefetch_chunks`
controls the bounded queue of target-grid chunks prepared ahead of the GPU.
Increasing it can absorb temporary CPU or storage stalls but cannot improve
steady-state throughput when regridding is consistently slower than inference.
RAM use grows with both `prefetch_chunks` and `time_chunk_size`; do not preload
the full regridded 75-year target-grid dataset.

The inference CLI displays progress, throughput, ETA, process CPU utilization,
process RAM, NVML GPU utilization, and device-wide used/total GPU memory by
default. Use `--no-progress` for logs, scripts, or other non-interactive
execution where progress updates are not wanted. GPU metrics show `n/a` when
NVML cannot query the selected device.

## Marginal finalizer (`finalize`)

The finalizer is the last operator in the chain: it corrects the per-pixel
statistics of the CNN output against native ERA5. For each pixel it learns the
model's own error distribution over a fit window, then applies that correction
to every day the model produces.

```bash
truss-downscale finalize --config configs/qdm.dev-family.example.yaml
```

```yaml
qdm:
  variables: [pr]
  input_file: null            # null = finalize the newest inference output
  fit_window: [2015-01-01, 2022-12-31]
  wet_threshold_mm: 1.0
  tail_clamp: true
  time_chunk_size: 128
```

- `pr` is corrected multiplicatively, wet-day occurrence is restored explicitly
  (deterministic frequency adaptation), and tails are clamped to the fit-window
  per-cell ERA5 maximum. `tasmax`/`hurs` are corrected additively; `hurs` is
  clipped to `[0, 100]`.
- Only the cells inside the coarse driver's bounding box (the SEA core) are
  corrected; the edge buffer keeps raw model values, matching the evaluation
  contract.
- Every invocation writes a UTC-timestamped version under
  `runs/<run-id>/finalize/<timestamp>/` containing the finalized NetCDF, the
  fitted artifact `qdm_fit.npz` with its sha256, and a manifest.
- The fitted artifact is per member and is applied unchanged to future periods;
  no truth exists there, so the manifest records the transfer assumption
  explicitly. Use the same artifact on both scenario sides of any comparison so
  the correction cancels in differences.
- Variables outside `qdm.variables` are copied unchanged. If `tasmax`/`hurs` are
  finalized downstream, recompute Heat Index from the finalized fields.

The `run` stage now chains `preprocess -> train -> evaluate -> infer ->
finalize`; the finalize step is skipped with a notice unless `qdm.enabled` is
true in the configuration.

## Data and preprocessing

The current pipeline uses three variables:

| Dataset variable | Description |
| --- | --- |
| `tasmax` | Daily maximum near-surface temperature |
| `hurs` | Near-surface relative humidity |
| `pr` | Daily precipitation |

Preprocessing is performed before training and records its metadata and
normalization statistics as run artifacts. Statistics and edge fill values are
computed from the training period only. Climate datasets and trained model
checkpoints are intentionally excluded from this repository because of their
size.

### Regridding method

The coarse field (`36 x 27`) is regridded onto the ERA5 grid (`181 x 201`) with
xESMF before it reaches the network. The method is configurable:

```yaml
preprocessing:
  regridding: bilinear              # default; smooth, mean preserving
  regridding_by_variable:           # per-variable overrides win
    pr: conservative
```

Supported methods are `bilinear`, `conservative`, `conservative_normed`,
`nearest_s2d`, and `patch`. `bilinear` preserves the mean but damps variance and
both tails; on ERA5 rain it lifts the wet-day fraction from 0.612 to 0.685 while
cutting p99 from 49.5 to 41.1 and the daily maximum from 556 to 315 mm/day.
`conservative` copies each coarse cell to the target cells it covers, so the
driver's own intensity survives (the result is blocky). `conservative` and
`nearest_s2d` need cell bounds, which xESMF infers from 1-D coordinates.

The resolved methods are written to `metadata.json` and to
`normalization.json` (`regrid_methods`). Inference uses the methods recorded
at preprocessing time, so a checkpoint is always served with the interpolation
it was trained on; artifacts that record nothing mean bilinear everywhere.


## Stage artifacts

Each run stores artifacts under `runs/<run-id>/`:

```text
runs/<run-id>/
├── preprocessing/
│   ├── X.npy
│   ├── Y.npy
│   ├── splits.npz
│   ├── normalization.json
│   ├── metadata.json
│   └── _SUCCESS
├── training/
│   ├── last.pt
│   ├── best.pt
│   ├── history.csv
│   ├── training.log
│   ├── manifest.json
│   └── _SUCCESS
└── evaluation/
    ├── test_metrics.csv
    ├── bias_metrics.csv
    ├── figures/
    │   └── tasmax_map_input_pred_target_bias.png
    └── _SUCCESS
```

`finalize` versions additionally contain:

```text
finalize/<timestamp>/
├── ssp245_<member>_finalized.nc
├── qdm_fit.npz
├── qdm_fit_manifest.json
├── manifest.json
└── _SUCCESS
```

`test_metrics.csv` contains standardized RMSE, MAE, SSIM, and physical-unit
precipitation-aware RMSE per channel. `bias_metrics.csv` compares the initial
GCM bias with the post-prediction bias in physical units. Existing artifacts
created before the dual-sided precipitation transform are not compatible with
the current checkpoint format and must be regenerated with `--force` and
`--restart`.

## Notebook experiments

The repository history also contains four Jupyter notebooks for an earlier
IFS/ERA5 downscaling experiment. These notebooks use four channels and a 6×
resolution change, and should be treated as a separate experimental workflow
rather than as the interface for the staged pipeline.

| Notebook | Model | Input/output |
| --- | --- | --- |
| [`unet.ipynb`](unet.ipynb) | SRUNet | `4 × 24 × 32` → `4 × 144 × 192` |
| [`unet_preupsample.ipynb`](unet_preupsample.ipynb) | U-Net | `4 × 144 × 192` → `4 × 144 × 192` |
| [`gan.ipynb`](gan.ipynb) | RRDB generator with residual discriminator | `4 × 24 × 32` → `4 × 144 × 192` |
| [`gan_preupsample.ipynb`](gan_preupsample.ipynb) | RRDB generator with residual discriminator | `4 × 144 × 192` → `4 × 144 × 192` |

The notebook variables are U10, V10, T2m, and 24-hour precipitation. Their
expected datasets are:

```text
data/
├── ifs_lowres_indonesia_2018-2022.zarr
└── era5_indonesia_2018-2022.zarr
```

The notebooks select a one-day forecast lead, split samples by date, compute
normalization statistics from the training split only, and restore
precipitation with `expm1` during evaluation. They require Jupyter and the
scientific Python stack used in the notebooks, including `xarray`, `zarr`,
PyTorch, `cartopy`, `xesmf`, and `kornia`.

## Project status

The staged CLI pipeline is the recommended entry point. The notebook workflow
is retained for reproducibility of the earlier IFS/ERA5 experiments. Neither
workflow includes the climate datasets or trained checkpoints in source
control.
