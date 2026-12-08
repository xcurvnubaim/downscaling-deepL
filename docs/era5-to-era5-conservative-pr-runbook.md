# M6 conservative-`pr` rerun — frozen runbook

| Item | Value |
|---|---|
| Status | prepared, not executed |
| Worktree | `/home/xcurv/work/downscaling-deepL-conservative-pr` |
| Base branch | `feat/configurable-regridding` at `0f0050f` |
| Combined branch | `feat/m6-conservative-pr-and-p3-upsample` |
| Run ID | `era5-to-era5-conservative-pr` |
| W&B | `truss-downscaling-v2` / `era5-to-era5-conservative-pr` |
| Artifact | `era5-to-era5-conservative-pr-model:best` |

## Why this run exists

The M6 baseline config does not set a regridding method, so the pipeline default is
`bilinear` for every variable. The coarse `36 x 27` input is regridded to `181 x 201`
*before* it reaches the network. The conservative fine-to-coarse remap used to build
the M3 training input does not survive that second, coarse-to-fine step.

This run changes exactly one factor:

| Variable | M6 baseline | This run |
|---|---|---|
| `tasmax` | bilinear | bilinear |
| `hurs` | bilinear | bilinear |
| `pr` | bilinear | **conservative** |

Everything else is frozen: seed 42, train 2015-2022, validation 2023, test 2024-2025,
Residual U-Net `depth=4/base_width=64`, `log1p` precipitation, `GlobalSSIML1(0.84)`,
100 epochs, learning rate `1e-3`, weight decay `1e-4`.

The 2024-2025 window is held out. Do not tune against it.

## Files

| File | Role |
|---|---|
| `configs/era5-to-era5-conservative-pr.yaml` | frozen training config |
| `configs/inference.era5-to-era5-conservative-pr.yaml` | ERA5 reconstruction arm |
| `configs/inference.ssp-to-era5-conservative-pr.yaml` | SSP2-4.5 `r1` transfer arm |
| `scripts/verify_era5_conservative_pr.py` | compact provenance checker |

## Preconditions

Run in an environment with xESMF/ESMF available. The repository's
`environment.yml` is the reference environment; Kaggle's stock image does not ship
ESMF, so the stock image is not sufficient for `run_preprocess`.

Required input files (the configs use the Kaggle `/data/...` names):

```text
/data/ERA5_daily_tasmax_hurs_pr_heatindex_sspgrid_036x27_SEA_2015_2025.nc
/data/ERA5_daily_tasmax_hurs_pr_heatindex_native_025deg_SEA_2015_2025.nc
/data/UKESM1_ssp245_r1i1p1f2_tasmax_hurs_pr_lowres_SEA_2015_2025.nc
```

The first file is M3 (`mochammadzharif/truss-era5-ssp-grid-sea`); the other two are in
`mochammadzharif/truss-downscaling-training-data`.

For a local or remote run, either place the files at those paths or edit the three
`data.*_file` entries in the config before the run. Do not change anything else.

## 1. Install and authenticate

```bash
cd /home/xcurv/work/downscaling-deepL-conservative-pr
python -m pip install -e '.[data,tracking,plots]'
export WANDB_PROJECT=truss-downscaling-v2
export WANDB_NAME=era5-to-era5-conservative-pr
wandb login
```

If the environment is already provided by `environment.yml`, only the W&B login is
needed.

## 2. Preflight the config

```bash
PYTHONPATH=src python - <<'PY'
from truss_downscaling.config import load_config
from truss_downscaling.preprocessing import _regrid_methods

config = load_config('configs/era5-to-era5-conservative-pr.yaml')
print(config.run['id'])
print(_regrid_methods(config))
PY
```

Expected:

```text
era5-to-era5-conservative-pr
{'tasmax': 'bilinear', 'hurs': 'bilinear', 'pr': 'conservative'}
```

Also confirm the branch tests pass:

```bash
PYTHONPATH=src python -m pytest tests/test_regridding.py -q
```

Expected: `8 passed`.

## 3. Run preprocessing, training and evaluation

```bash
PYTHONPATH=src python -m truss_downscaling.cli run \
  --config configs/era5-to-era5-conservative-pr.yaml \
  --force --restart
```

The module form works without installing the console script. If the package was
installed with `pip install -e '.[data,tracking,plots]'`, the equivalent
`truss-downscale run ...` command is also available.

`--force` rebuilds preprocessing; `--restart` starts from fresh weights. Omit
`--restart` only when intentionally resuming an interrupted run of this same ID.

Outputs:

```text
runs/era5-to-era5-conservative-pr/
├── preprocessing/
│   ├── X.npy
│   ├── Y.npy
│   ├── splits.npz
│   ├── normalization.json
│   ├── metadata.json
│   └── _SUCCESS
├── training/
│   ├── best.pt
│   ├── last.pt
│   ├── history.csv
│   ├── training.log
│   ├── manifest.json
│   └── _SUCCESS
└── evaluation/
    ├── test_metrics.csv
    ├── bias_metrics.csv
    └── figures/
```

## 4. Verify provenance before quoting any number

```bash
PYTHONPATH=src python scripts/verify_era5_conservative_pr.py --stage all
```

The checker verifies:

- config methods are exactly `bilinear / bilinear / conservative`;
- `normalization.json` and `metadata.json` record the same methods;
- train/validation/test dates are exactly 2015-2022 / 2023 / 2024-2025;
- `best.pt` carries `checkpoint_version=2` and the same `norm_stats.regrid_methods`.

If any check fails, stop. Do not repair the metadata by hand; rerun preprocessing.

## 5. Inference

The branch serves each variable with the method recorded in the checkpoint, so the
inference configs do not need a regridding block.

ERA5 reconstruction arm:

```bash
PYTHONPATH=src python -m truss_downscaling.cli infer \
  --config configs/inference.era5-to-era5-conservative-pr.yaml
```

SSP2-4.5 `r1` transfer arm:

```bash
PYTHONPATH=src python -m truss_downscaling.cli infer \
  --config configs/inference.ssp-to-era5-conservative-pr.yaml
```

## 5a. L2 loss variant

`configs/era5-to-era5-conservative-pr-l2.yaml` is a separate one-factor ablation:
it keeps the conservative-`pr` regridding, split, seed, architecture and schedule,
but selects `training.loss: l2`. The loss is computed in the preprocessed target
space, so precipitation is L2 on `log1p(pr)`, not raw mm/day.

```bash
PYTHONPATH=src python -m truss_downscaling.cli run \
  --config configs/era5-to-era5-conservative-pr-l2.yaml \
  --force --restart
```

The original `configs/era5-to-era5-conservative-pr.yaml` remains unchanged and
continues to use `GlobalSSIML1(alpha=0.84)`. Do not compare the two runs without
naming the loss difference.

## 6. Comparison contract

Score this run and the M6 bilinear baseline on the same harness, same mask, same
dates. Report validation 2023 and held-out test 2024-2025 separately.

| Variable | Required metrics |
|---|---|
| `pr` | bias and bias %, variance ratio, p95/p99 ratios, wet-day fraction, wet-day intensity, daily pattern correlation, MAE, monthly spatial RMSE |
| `tasmax` | bias, MAE, variance ratio, p95/p99 ratios, pattern correlation |
| `hurs` | bias, MAE, variance ratio, pattern correlation |
| Heat Index | MAE, bias, pattern correlation |

Decision rule: keep the conservative-`pr` variant only if it improves precipitation
amplitude/tails **and** does not regress temperature or humidity. A failure is a
result; do not tune on the test window.

This run does not reopen the canonical `pr` fitness gate. Promotion still requires
the L1-L4 evidence in `Precipitation Accuracy Recovery - Plan`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `truss-downscale: command not found` | Use `PYTHONPATH=src python -m truss_downscaling.cli ...`, or install the package editable with `python -m pip install -e '.[data,tracking,plots]'` |
| `No module named 'xesmf'` | Run inside the `environment.yml`/`truss-xesmf` conda environment; the stock Python and Kaggle image do not ship ESMF |
| `No module named 'wandb'` | Install the tracking extra: `python -m pip install -e '.[tracking]'` |
| `FileNotFoundError` for `/data/...` | Edit the three `data.*_file` paths in the configs, or symlink the real files to those paths |
