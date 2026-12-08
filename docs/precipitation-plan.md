# Precipitation handling plan

## Status

The previous attempt (per-channel physical-space composite loss + new distribution
metrics) has been withdrawn. The repository is back to the committed objective
(`GlobalSSIML1` in `training.py`) and the committed evaluation outputs.

One unrelated change is **kept**: the regrid border-fill fix in
`inference.py`, plus its regression test in `tests/test_inference_fill.py`.
That is a correctness bug (borders were filled with `log1p(log_mean)` instead of
`log_mean`), not a loss-design decision.

## The problem

A deterministic head trained with a conditional-mean/median objective cannot
reproduce sub-grid variability. For precipitation this shows up as:

- under-dispersed fields (variance ratio < 1),
- damped extremes (p95/p99 too low),
- excessive light drizzle, or too many near-zero days.

This is a property of the *head*, not of the loss weights. No re-weighting of a
single deterministic regression fixes it; the target statistic is still a
conditional mean/median.

## Constraints in this codebase

1. `ResidualUNet` has a single 1x1 head, `out_channels == in_channels`, and a
   global residual `x = model(x) + x`. One deterministic value per pixel.
2. Model selection uses `val_loss`, the mean criterion over standardized
   targets. Any new objective changes which checkpoint is "best".
3. `CHECKPOINT_VERSION == 2`. Changing the head or target encoding requires a
   version bump and touching `training.py`, `evaluation.py`, `inference.py`.
4. Precipitation is stored as standardized `log1p`, decoded with
   `expm1` clipped at zero.
5. Raw GCM input is available at inference time, so post-processing may use
   either the raw GCM or the model output.

## Options

| Option | Fixes dispersion | Architecture change | Checkpoint change | Standard practice |
|---|---|---|---|---|
| **A. Plain objective + QDM post-processing** | Yes, at output level | No | No | Yes (climate downscaling) |
| B. Distributional head, NLL/CRPS | Yes, at model level | Yes | Yes (v3) | Yes (probabilistic ML) |
| C. Wet/dry classifier + intensity regressor | Partly | Yes (two models) | Yes | Moderate |
| D. Re-weighted deterministic loss | No | No | Maybe | No |

**Recommendation: A**, in phases, because it fixes the reported failure mode
without changing the model, the checkpoint format, or the training criterion.

---

## Phase 0 — baseline (no code)

Run the existing pipeline end to end on the current checkpoint and archive
`evaluation/test_metrics.csv` and `evaluation/bias_metrics.csv`. These numbers
are the acceptance baseline; without them a post-processing gain cannot be
demonstrated.

## Phase 1 — training objective

Keep the objective that is already committed. Do not add a hand-weighted
composite.

If a textbook objective is wanted, run a controlled ablation of `MSE` vs `L1`
vs the current `SSIM+L1` using only `val_loss` and the Phase 0 metrics as the
decision rule, and pick one. Do not tune term weights by hand.

## Phase 2 — quantile delta mapping (QDM)

Post-process precipitation only, after the model and before writing output.

Method (Cannon et al. 2015):

1. Fit empirical CDFs on the **training** split: model output `F_model` and
   observed ERA5 `F_obs`, separately for the historical period.
2. For a value `x`, compute `p = F_model(x)`.
3. Map with a multiplicative delta:
   `x* = F_obs^-1(p) * (x / max(F_model^-1(p), eps))`.
4. Handle dry days explicitly: values below the wet threshold are set to 0 and
   excluded from the fit; re-apply the threshold after mapping.
5. Interpolate the quantile function monotonically; clamp beyond the fitted
   range (tail extrapolation is a later refinement, not part of the first cut).

Fit on train, validate on validation, report on test. No test-split leakage.

Implementation:

- new `src/truss_downscaling/postprocess.py`: `fit_qdm`, `apply_qdm`,
  artifact read/write;
- new artifact `postprocessing/quantile_mapping.json` containing the fitted
  quantiles, the wet threshold and a fingerprint of the preprocessing run;
- new CLI stage `postprocess` in `cli.py`, run after `train`/`evaluate`;
- `inference.py` loads the artifact if present and applies it to `pr` only,
  leaving `tasmax`/`hurs` untouched. Missing artifact = current behaviour.

Config:

```yaml
postprocessing:
  precipitation:
    method: qdm          # qdm | qm | none
    channel: pr_era5
    wet_threshold: 0.1   # mm/day
    n_quantiles: 100
    tail: clamp          # clamp | extrapolate
    epsilon: 0.01
```

`qm` (plain quantile mapping) is the fallback if QDM proves unstable on short
records; the interface is the same.

## Phase 3 — verification metrics

Keep `test_metrics.csv` and `bias_metrics.csv` exactly as they are so existing
consumers do not break. Add a separate `precipitation_metrics.csv`:

- continuous: RMSE, MAE, bias, Pearson and Spearman correlation, KGE;
- distributional: variance ratio, p95, p99, wet-day fraction, wet-day
  intensity, quantile–quantile summary;
- categorical at 1 / 10 / 20 mm/day: POD, FAR, CSI, frequency bias.

Report each row twice: `raw` and `postprocessed`, so the QDM gain is explicit.

Implementation: `src/truss_downscaling/verification.py` (pure numpy, no data
dependency) called from `evaluation.py`; config key
`verification.thresholds: [1, 10, 20]`.

## Phase 4 — optional, only if QDM is insufficient

A distributional head (option B): predict gamma or log-normal parameters for
`pr` and train with NLL/CRPS. This is the principled fix, but it changes the
head, the checkpoint contract (`CHECKPOINT_VERSION` 3), `to_physical_targets`,
and inference decoding. Treat it as a separate project, decided with Phase 3
evidence.

---

## Files touched

| File | Change |
|---|---|
| `src/truss_downscaling/postprocess.py` | new: QDM fit/apply + artifact IO |
| `src/truss_downscaling/verification.py` | new: precipitation verification metrics |
| `src/truss_downscaling/evaluation.py` | add `precipitation_metrics.csv` (additive only) |
| `src/truss_downscaling/inference.py` | optional QDM application to `pr` |
| `src/truss_downscaling/cli.py` | `postprocess` subcommand |
| `configs/*.example.yaml` | `postprocessing` and `verification` blocks |
| `tests/test_postprocess.py` | new |
| `tests/test_verification.py` | new |

No changes to `training.py`, `models/`, or `CHECKPOINT_VERSION`.

## Acceptance criteria

- `pr` variance ratio in `[0.95, 1.05]`;
- `p99` ratio within ±15% of the observed `p99`;
- wet-day fraction within ±5 percentage points;
- CSI at 10 mm/day improves against Phase 0;
- RMSE degrades by no more than 5% (a bias fix that destroys RMSE is not a win);
- `tasmax` and `hurs` metrics unchanged.

## Risks

- Short records make the fitted quantiles noisy; use k-fold or at least
  train/validation separation.
- Naive QM reintroduces drizzle; the wet threshold must be applied before and
  after mapping.
- Tail extrapolation beyond the observed maximum is unstable; clamp in v1.
- The artifact must be fingerprinted against the preprocessing run, or a stale
  mapping will be applied silently.

## Explicitly not doing

- No hand-weighted multi-term physical loss. It is not a proper scoring rule
  and its weights were chosen by inspection.
- No additive noise term to inflate variance; it satisfies a variance target
  while making the field less accurate.
