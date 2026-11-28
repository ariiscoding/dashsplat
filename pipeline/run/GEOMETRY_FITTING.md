# Bounded multi-view geometry experiment

`geometry_fit.py` optimizes Gaussian positions, orientations, sizes, colors and
opacity against real photographs with fixed cameras. It also splits, clones,
prunes and seeds points. **All optimized geometry is estimated.** Initialization
labels do not assert that a point remains on its original measured surface.
This is an experimental local reconstruction path, not a vehicle calibration
solver or an automatic quality pass.

It uses the same isolated, pinned MetalSplat checkout and compatible PyTorch as
[the appearance experiment](FITTING.md). Keep inputs, dependencies, output,
renders and logs outside this repository. Run real inputs under a network-denied
sandbox. No generated teacher images or telemetry scale are used by this fitter.

## Inputs

Start with the private manifest contract in [FITTING.md](FITTING.md). Its original
capture IDs must keep training and holdout sources separate. Add:

- `seed_origins`: relative NPZ path with an integer `kind` array, one value per
  initial Gaussian: 0 for measured-surroundings initialization, 1 for an
  estimated-plane initialization.
- `training_priors`: relative NPZ path with `view_ids`, `depth`, `component`,
  `road` and `sky`. View IDs must match the training views in manifest order.
  No holdout priors are accepted.
- Optional `reference_view_id`: a training view for the two diagnostic novel
  camera positions.

Every view must have the same image dimensions. Prior arrays have shape
`(training_views, height, width)`. `depth` is finite, nonnegative camera-z depth
in the model's coordinate units, with zero for missing support. `component` is
an integer: -1 for a miss, 0 for measured surroundings, 1 for estimated plane.
Positive depth and a known component must agree. `road` and `sky` are boolean
semantic masks on exactly the same pixel grid. Their presence does not prove
that every allowed pixel is static or correctly classified.

Supply depth priors from the declared training geometry, with source identities
and coordinate conventions independently checked. Integer OpenCV pixels are
converted consistently to the renderer's half-integer sample convention.

### Optional inferred-depth fallback policy

Set the private manifest field `"inferred_depth_fallback": "disabled"` to seed
new points only where a positive composite depth prior already exists. Every
per-view fallback depth becomes zero; missing-depth non-road pixels cannot
produce inferred-depth seeds. Supported measured-surroundings and estimated-plane
seeds remain eligible, and full-static loss masks still include uncovered pixels.
This option does not freeze geometry or prevent splitting, cloning, or movement
of existing points; optimized geometry remains estimated.

Omitting the field, or setting it to `"median_measured_nonroad"`, preserves the
existing behavior: a training view may use the fixed median of at least 100 allowed,
measured, non-road, non-sky depth-prior pixels beyond the near plane. No holdout
depth contributes. Unknown road and sky pixels never receive this fallback.
Only those two string values are accepted; null, booleans and misspellings fail
CPU validation.

`--validate-only` resolves and reports the effective policy and per-training-view
fallback depths using the same CPU calculation as fitting, including the derived
near plane. This also checks the existing seed-spacing/visibility prerequisites
before importing PyTorch or MetalSplat. `plan.json` and `report.json.settings`
record that policy, its depth rule and effective depths. `report.json` additionally
records `inferred_nonroad_seed_count` (new seeds added, excluding later clones),
while seed events and lineage retain the origin of each proposal. Disabled
inference fails closed if a kind 3 inferred
proposal ever reaches the training loop.

### Optional scale ceilings for longer paths

Without `scale_bounds`, the existing formulas are unchanged: the split threshold
is `max(0.01 * camera_extent, median_seed_spacing)` and the maximum axis sigma
is `max(0.1 * camera_extent, 2 * p99_initial_max_axis_sigma)`. A longer camera path
can increase both without providing more local surface support.

An optional private manifest object `scale_bounds` must contain both numeric
fields `split_sigma_ceiling_model_units` and `max_sigma_ceiling_model_units`.
Each must be finite and positive, and the split ceiling must be smaller than
the maximum ceiling. Effective thresholds are the smaller of the existing
default and the respective ceiling. They must satisfy
`minimum_sigma < effective_split_sigma < effective_maximum_sigma`.
Every initial seed axis must fit under the effective maximum (allowing only
float32 rounding tolerance); an oversized initialization fails CPU validation
instead of being silently clipped. These stricter checks apply only when the
option is present. The effective maximum also bounds optimized axes and new
seed footprints. Point and step caps remain 150,000 and 3,000.

Declare ceilings using only local training geometry before fitting; do not
choose them from holdout scores or images. One possible documented policy uses
local camera windows and supported seed spacing/footprints rather than the full
path radius. This is a chosen bound, not a geometric accuracy guarantee. Values
from an earlier run are reusable only when its coordinate scale matches the
new bundle. Keep all derived values and their provenance outside this repository.
`plan.json` records the default, declared, and effective split/maximum values.
`--validate-only` checks explicit ceilings on CPU, using SciPy for seed spacing;
`preflight_scale_bounds(seeds, train, ceilings)` exposes the same calculation
without importing PyTorch or MetalSplat.

## Run and evaluate

CPU-only validation imports neither PyTorch nor MetalSplat:

```sh
"$PRIVATE_PYTHON" pipeline/run/geometry_fit.py \
  --manifest "$PRIVATE_INPUT/manifest.json" --validate-only
```

After reviewing the inputs and releasing any other GPU job, run a short probe:

```sh
/usr/bin/sandbox-exec -p '(version 1) (allow default) (deny network*)' \
  "$PRIVATE_PYTHON" pipeline/run/geometry_fit.py \
  --manifest "$PRIVATE_INPUT/manifest.json" \
  --source "$PRIVATE_METALSPLAT" --output "$PRIVATE_PROBE" \
  --steps 100 --allow-mps
```

A finite probe with useful **training** improvement can justify a separately
declared final run from the same initialization, using `--steps 3000` and a fresh
output directory. Do not use holdout scores to select a checkpoint or tune this
run's settings. The code limits steps to 3,000 and points to 150,000. Growth ends
at step 2,000, followed by settling in the full run. It checks live PyTorch MPS
allocations against 4 GiB at progress checkpoints; this is not a limit on total
process memory or driver caches.

The loss scores every allowed static RGB pixel, including uncovered background.
It uses degree-zero color and fixed camera poses/intrinsics. Densification uses
the pinned implementation's optimizer-state migration. Seed candidates must be
allowed, non-sky, poorly covered training pixels with sufficient RGB residual.
Composite depth has priority. Unless the optional fallback is disabled, an
explicitly labelled inferred seed may use a
fixed median of initial measured non-road depths for that training view when
depth is absent. Unknown road pixels never receive this fallback. Inferred
depth remains an assumption that subsequent views must test.

`before.ply` and `after.ply` are native Gaussian-viewer files. Private reports
include full-static training/holdout error, coverage, rendered depth changes,
growth events, memory observations and displacement by initialization origin.
The lineage NPZ retains each point's root, parent, birth step and source pixel
where applicable. `before/` and `after/` also contain source, holdout and modest
novel-view renders. Novel positions are diagnostic and have no target image.

Lower loss or larger coverage is not sufficient. Inspect the actual native
viewer, compare untouched source/holdout images, and check novel views for
fragmentation, stretched surfaces and foreground/background confusion before
sharing a preview. Retain failed runs and their limitations.
