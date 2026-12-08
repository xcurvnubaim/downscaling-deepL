# Learned-upsample downscaler (P3)

`LearnedUpsampleUNet` takes the raw coarse `36 x 27` driver and performs the
coarse-to-fine mapping inside `forward`. Nothing in preprocessing expands the
field, so a run with this model does not need xESMF for regridding.

## Why

The production `ResidualUNet` receives a bilinearly expanded field, which
(a) fixes the interpolation weights before training and (b) injects derivative
kinks at every `1.875 x 1.25` driver-cell edge. P3 in
`Model Preprocessing Change - Plan` asks whether letting the network own the
front end removes that imprint and keeps `tasmax` skill.

## How it works

```text
coarse x (3 x 36 x 27)
  -> coarse_encoder (3x3 conv, BN, ReLU)
  -> coordinate-aware bilinear sampler to 181 x 201
  -> refine (2 residual blocks)
  -> base = sample(x) + base_head(features)
  -> residual U-Net body on features -> correction
  -> output = base + correction
```

- **Alignment.** The sampler grid is built from the actual first/last cell
  centres of the two prepared grids (`coarse_lat`, `coarse_lon`, `fine_lat`,
  `fine_lon`), not from a same-extent assumption. The LON ratio is not an
  integer (201/27), so a stride-7 transposed conv would drift by more than ten
  fine cells across the domain; the coordinate grid avoids that.
- **Residual start.** Both output heads are zero-initialized, so an untrained
  model reproduces the bilinear base exactly in normalized output space (the
  same convention as the production residual model). In physical space the
  normalized input is mapped through the target statistics, exactly as the old
  residual add was; training learns the remaining level/scale correction.
- **No preprocessing regrid.** `preprocessing.regrid: none` keeps `X.npy` at
  `N x 3 x 36 x 27`; the target stays `N x 3 x 181 x 201`. Normalization now
  stores `input_grid`, `target_grid`, and `regridding` so training, evaluation,
  and inference can check the contract.

## Running it

```bash
truss-downscale preprocess --config configs/learned-upsample.experimental.yaml
truss-downscale train --config configs/learned-upsample.experimental.yaml
truss-downscale evaluate --config configs/learned-upsample.experimental.yaml
```

Inference works without xESMF for this checkpoint: `run_infer` reads the
coarse source, standardizes it, calls the model, and writes the fine target
grid. The manifest records `regridding: none`.

## Caveats

- Experimental. It does not change the canonical downscaling contract; P0/P1
  still gate any GPU spend, and one change per run.
- The evaluation `before` baseline reuses the model's fixed sampler when it
  exposes one, so `before` is exactly the base the model starts from. It is not
  the xESMF/scipy bilinear operator behind the 2026-09-30 table, so do not
  subtract these scores from that table until P0 pins one operator. Models
  without a sampler fall back to bilinear in `evaluation.py`.
- The sampler assumes ascending latitude and longitude, matching the prepared
  TRUSS datasets. A descending-latitude source needs the grid flipped.
- `pr` remains a variance/conditional-mean problem; this front end does not
  promise to fix it.
