# Fixed-camera appearance experiment

For a separate experiment that also optimizes geometry and point density, see
[bounded multi-view geometry fitting](GEOMETRY_FITTING.md).

`fixed_camera_fit.py` fits RGB, opacity, and bounded tangent footprint changes to
existing measured Gaussian seeds. It preserves every centre, orientation, and
normal thickness. It does not complete missing surfaces, calibrate a vehicle,
estimate camera poses, or establish reconstruction quality.

Use the isolated `tchauffi/metalsplat` checkout at
`84e8c3a433f71c107e9387d3f72a765436c11f6e`, Python 3.12 or later, NumPy, Pillow,
and a compatible PyTorch with `torch.mps.compile_shader`. The renderer imports
directly from the source checkout; no system package installation or compiled
extension is needed. `tools/test_metalsplat_smoke.py` checks a tiny synthetic
forward/backward pass after the shared GPU is available.

All real inputs, manifests, source checkouts, logs, renders, and fitted outputs
belong outside the application checkout. The manifest is self-contained:
relative asset paths may not escape its directory, including through symlinks.

## Manifest contract

The JSON root contains:

- `format`: `dashsplat-fixed-camera-fit-v1`.
- `seeds`: relative NPZ path.
- `geometry_source_ids`: original capture IDs used to create the seeds.
- `views`: training and independent holdout view records.

Each view has `id`, `source_id`, `split` (`train` or `holdout`), `image`, `mask`,
`K` (3 by 3), `world_from_camera` (4 by 4), and `pixel_center`
(`opencv_integer` or `half_integer`). Images are RGB uint8. Masks are binary
single-channel uint8, with 255 meaning an allowed static pixel. The mask must
include **all** valid static image pixels, not only those with stereo depth or
rendered coverage. All crops/rectifications of an original capture share one
`source_id`; source IDs must not cross the train/holdout split. Every geometry
source must be a training source. At least two training and two holdout views
are required. Holdout images must not seed the geometry or optimize parameters.

Cameras are zero-skew pinholes in OpenCV axes (x right, y down, z forward).
Positions, cameras, and Gaussian axes use one shared world frame. Source images
from distorted lenses must already be resampled into the declared pinholes;
their masks must exclude invalid remap footprints. For `opencv_integer`, the
adapter adds 0.5 to the principal point to match MetalSplat's half-integer raster
sample centres. It never adjusts the supplied pose.

The seeds NPZ contains finite float arrays:

- `means`: N by 3 positions.
- `scales`: positive N by 3 Gaussian standard deviations; the first two axes are
  tangent directions and the third is the fixed surface normal thickness.
- `quats`: N by 4 unit quaternions in wxyz order, mapping local axes into world.
- `colors`: N by 3 RGB in [0, 1], in the same image color encoding as the target.
- `opacities`: N probabilities in [0.05, 0.98].

Keep seed footprints tied to actual sampling support. The fitting bounds are
not permission to choose large seeds that fill unseen surfaces.

## Validation and a bounded run

CPU validation imports neither PyTorch nor MetalSplat:

```sh
"$PRIVATE_PYTHON" pipeline/run/fixed_camera_fit.py \
  --manifest "$PRIVATE_INPUT/manifest.json" --validate-only
```

After the concrete inputs have been reviewed and the shared GPU released, run
the small experiment under the macOS network-denied sandbox:

```sh
/usr/bin/sandbox-exec -p '(version 1) (allow default) (deny network*)' \
  "$PRIVATE_PYTHON" pipeline/run/fixed_camera_fit.py \
  --manifest "$PRIVATE_INPUT/manifest.json" \
  --source "$PRIVATE_METALSPLAT" --output "$PRIVATE_OUTPUT" \
  --steps 100 --allow-mps
```

The output directory must not already exist. The CLI applies umask 077. Training
is capped at 1,000 steps. Tangent standard deviations are restricted to
[0.8, 1.25] times the seeds, RGB changes to ±0.15, and opacity changes to ±0.20
(also bounded to [0.05, 0.98]). The loss is full allowed-static L1 plus a small
parameter-change prior. It includes uncovered pixels rendered as the fixed
background; it never masks the objective by current coverage. Camera order and
step count are deterministic; holdout scores do not select a checkpoint.

`before.ply` and `after.ply` use native viewer Gaussian fields. `fitted.npz`
retains physical parameters. Per-view before/after PNGs use identical cameras,
masks, backgrounds and render settings. `report.json` records settings, full
static-image MAE/RMSE/PSNR, separate coverage, timing and immutable quantities;
`inputs.json` records input hashes. These files remain private. Full-image
scores and independent pose-matched visual comparison are both needed: a lower
photometric loss alone does not make a successful preview.

The synthetic CPU tests run with `python -m unittest
pipeline.run.test_fitting_contract pipeline.run.test_fixed_camera_fit` from the
checkout root. NumPy and Pillow are required; PyTorch is optional for tests.
When PyTorch is absent, only the three tensor/gradient tests are skipped;
manifest, metric aggregation, and PLY export checks still run. With PyTorch
installed, all tests use CPU tensors and require neither MetalSplat nor a GPU.
