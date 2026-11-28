# Experimental local sparse preview

`sparse.py` is a CPU-only fallback for a new six-camera drive with no validated
vehicle rig. It triangulates photographic feature tracks with COLMAP, estimates
image-camera parameters, and exports the largest connected reconstruction to the
native orbitable viewer. The small markers are measured feature points, not
trained Gaussian splats or dense surfaces. No Model 3 rig is loaded.

This can establish that a recording supports a visual 3D reconstruction. It does
not complete the production calibration, road, depth, masks or splat-fit stages.
In particular, the exported camera path is not a vehicle axle pose. A low fitting
error or participation by all six cameras is not held-out calibration validation.

`quality.py` now rejects obvious geometric failures before export: recovered
camera mounts that rotate or translate relative to one another, camera paths
that require incompatible scales against speed telemetry, and large joint
trajectory-shape/height disagreement. It needs at least eight synchronized
frames for a rigid-pair check. The generic thresholds are documented in
`quality.THRESHOLDS`; they are diagnostic bounds, not factory specifications.
Missing evidence or absence of detected failure is always **unvalidated**,
never a validated result. A single camera cannot establish a six-camera rig.

Failed geometry is blocked by default. `--diagnostic` on the sparse, export, or
stereo command permits an explicitly failed inspection artifact. The summary
status and reasons appear in `map.json`; full local audit evidence remains in
`provenance.json`. Stereo rechecks relative camera poses and inherits an earlier
failure. Disparity consistency cannot repair an invalid camera solution.

## Keep the data outside the checkout

Use an explicitly private, local directory that is not cloud-synced. The pipeline
writes decoded photographs, telemetry, a COLMAP database, camera parameters and
scene geometry there. The SfM and export commands reject output paths inside the
checkout, including symlinks that resolve into it. Their detailed logs may also
contain camera parameters; keep those logs private. Do not commit or upload any
of these files.

Set up an isolated Python environment and an installation directory. The example
paths are placeholders; use your own local paths. Dependencies are installed only
in the selected virtual environment. PyCOLMAP 4.2.1 supplies its CPU reconstruction
backend, so this preview does not need a system Ceres installation or GPU service.

```sh
export RS_INSTALL=/absolute/path/to/private-dashsplat
export DASHSPLAT_CODE=/absolute/path/to/dashsplat
umask 077
mkdir -p "$RS_INSTALL/envs" "$RS_INSTALL/third_party"
python3 -m venv "$RS_INSTALL/.venv"
"$RS_INSTALL/.venv/bin/python" -m pip install \
  pycolmap==4.2.1 av opencv-python-headless numpy scipy pillow
ln -s "$DASHSPLAT_CODE/pipeline" "$RS_INSTALL/pipeline"
```

Stage one continuous unencrypted six-camera recording in `$RS_INSTALL/clips`.
Use the regular runner to validate the roster, H.264 dimensions and Tesla SEI
clock, then decode a moving window. Here `5 25` is only an example: choose an
actual 20-second moving interval using that recording's telemetry.

```sh
cd "$DASHSPLAT_CODE"
"$RS_INSTALL/.venv/bin/python" pipeline/run/drive.py run "$RS_INSTALL/clips" \
  --name local-preview --window 5 25 --only inventory \
  > "$RS_INSTALL/inventory.log" 2>&1
"$RS_INSTALL/.venv/bin/python" pipeline/run/drive.py run "$RS_INSTALL/clips" \
  --name local-preview --window 5 25 --only ingest \
  > "$RS_INSTALL/ingest.log" 2>&1
"$RS_INSTALL/.venv/bin/python" pipeline/run/drive.py status --name local-preview
```

The status command prints the active workspace. Its `data/drive` subdirectory is
the input to the preview command. Keep source path, name and window unchanged
when resuming ingest. Run SfM in a fresh directory each time; it does not resume a
partially reconstructed database or overwrite an existing scene.

```sh
export DASHSPLAT_INGEST=/absolute/path/to/active-workspace/data/drive
"$RS_INSTALL/.venv/bin/python" pipeline/run/sparse.py "$DASHSPLAT_INGEST" \
  --work "$RS_INSTALL/sfm-attempt-1" \
  --scene "$RS_INSTALL/scene/local-sparse" \
  --window 5 25 --hz 1 --width 1000 --threads 6 --max-seconds 900 \
  > "$RS_INSTALL/sfm-attempt-1.log" 2>&1
```

The time limit applies to incremental mapping, after feature extraction and
matching. The default selection has up to 21 frames per camera for 20 seconds.
Exhaustive matching cost grows approximately with the square of the image count.
All image processing is local; this path downloads no neural weights.

## Inspect the result locally

`sfm-attempt-1/reconstruction-report.json` records selected and registered image
counts, per-camera coverage, connected-component count and fitting error. Only
the largest connected model is exported; disconnected components are not laid
on top of one another. `scene/local-sparse/provenance.json` records the actual
preview duration, reference camera, scale status and limitations.

Build the viewer with its normal project dependencies, then serve the built
viewer and the external scene directory on loopback:

```sh
cd "$DASHSPLAT_CODE/viewer"
npm install
npm run build
RS_SCENES="$RS_INSTALL/scene" npm run preview -- --host 127.0.0.1 --port 8090 --strictPort
```

Open `http://127.0.0.1:8090/?scene=local-sparse&mode=stitched&paused=1`.
The viewer recognizes `map.kind = "sparse-preview"`: it labels the scene as a
sparse preview and omits the default vehicle rig and synthetic vehicle/road
presentation. Drag to orbit, scroll to zoom, and use the timeline to inspect the
registered reference-camera path. The viewer may cover less than the requested
window if some images could not be registered.

## What remains unverified

- Focal length and distortion start from generic lens-model guesses and are fitted
  from the selected images. There is no factory calibration, Model X mounting
  measurement or validated rigid six-camera transform.
- A short or mostly straight drive can leave camera parameters poorly constrained.
  The reprojection error measures fit on used observations, not unseen accuracy.
- Bodywork, moving vehicles and repeated textures can produce incorrect tracks.
  This preview has no semantic masking or rolling-shutter compensation.
- Scale is estimated from reference-camera travel versus speed telemetry only
  when the exporter has enough consistent evidence. Otherwise the output uses
  arbitrary SfM units. Even accepted telemetry scale has no metric accuracy claim.
- Up is estimated from reconstructed camera orientation or the camera-path plane.
  It is a display convention, not a measured road surface.
- Holes and sparse point coverage are expected. The export does not invent road
  surfaces, buildings or sky to fill them.

To run the production pipeline, the first requirement is still a separately
validated six-camera calibration and body masks for the actual vehicle. This
preview's COLMAP model is evidence for further calibration work, not a replacement
`calib/rig.json`.

## Optional temporal stereo experiment

`stereo_preview.py` can add photographic point measurements from consecutive
images of one fitted side camera. It uses CPU SGBM stereo with the existing SfM
poses and lens parameters. It requires a telemetry-scaled sparse scene and a
non-collinear camera path to recover exactly the same display transform.

```sh
"$RS_INSTALL/.venv/bin/python" pipeline/run/stereo_preview.py \
  --model "$RS_INSTALL/sfm-attempt-1/models/0" \
  --images "$RS_INSTALL/sfm-attempt-1/images" \
  --sparse-scene "$RS_INSTALL/scene/local-sparse" \
  --out "$RS_INSTALL/scene/local-stereo" --camera left_pillar \
  > "$RS_INSTALL/stereo.log" 2>&1
```

Use the selected model number from the reconstruction report; `0` above is only
an example. This path supports a shared `SIMPLE_RADIAL` or `RADIAL_FISHEYE` lens
model. Fisheye pairs use angular-distortion rectification with the fitted lens
parameters, rather than treating them as ordinary radial pinhole distortion.
It rejects non-horizontal rectified baselines, invalid disparities, left/right
disagreement over one pixel, large brightness disagreement, out-of-image samples,
depths outside 2–90 estimated metres, and triangulation angles below 1.5 degrees.
It then thins points into 15 cm voxels. Synthetic tests check both baseline signs,
known-plane depth, and reconstruction-to-viewer alignment.

Optional `--masks /private/path/to/allow-masks` excludes pixels in both source
images before accepting stereo points. For image `left_pillar/000001.jpg`, supply
`left_pillar/000001.jpg.png` under that directory: a single-channel uint8 PNG at
the exact original image dimensions, with 255 allowing a pixel and 0 excluding
it. Missing, resized, nonbinary or color masks fail explicitly. The exporter
rejects rectification interpolation footprints and 5×5 matching blocks that
touch excluded pixels. Pair reports record the rejected sample count. Mask
generation is separate: conservative movable-class and ego-body masks are useful,
but a semantic allow mask does not prove that a surviving surface is stationary.
It also cannot repair camera poses fitted to contaminated feature tracks.

These checks do not establish scene accuracy. Temporal stereo assumes static
surfaces; moving objects and repeated patterns may still be incorrect. Its scale
inherits the unvalidated sparse-camera solution. The viewer retains its sparse
preview label and omissions; the output is a filtered point cloud, with no fitted
surfaces, independent calibration validation, or generative filling.

Do not assume the default 1 Hz SfM selection is suitable for nearby road stereo.
The closest recoverable depth is approximately focal length in pixels times
camera separation divided by the maximum disparity. Large camera separation can
exclude the road near the vehicle even while distant points pass every stereo
consistency check. Use closer native frames with independently estimated poses;
interpolating unverified poses does not solve this problem.

Before treating a window as a useful preview, compare a source photograph with
the actual render from its corresponding camera and from the intended chase
view. Require a recognizable stretch of road and coherent surrounding features.
Point counts, low fitting error, successful tile loads and working controls are
not a substitute for this check. Keep comparisons and their images private.

## Optional multiview depth surface samples

`depth_preview.py` is a model-independent exporter for predictions made locally.
It does not download models, run inference, or certify camera calibration. The
input NPZ contains `images` (uint8 RGB, N×H×W×3), camera-z `depth`, `confidence`
and boolean `mask` (N×H×W), `intrinsics` (N×3×3), `world_from_camera` (N×4×4,
OpenCV camera-to-world axes), and increasing `timestamps` (N). Images and depth
share the same pixel grid, using integer OpenCV pixel centres.

```sh
"$RS_INSTALL/.venv/bin/python" -m pipeline.run.depth_preview \
  --prediction "$RS_INSTALL/prediction.npz" \
  --out "$RS_INSTALL/scene/depth-attempt-1"
```

The exporter checks depth agreement, round-trip reprojection and ray parallax
against other views before retaining estimated surface samples. It removes depth
discontinuities, preserves a local tangent plane for each Gaussian sample, and
records the display resampling used after voxel thinning. These are untrained
surface samples. Correlated model errors can survive every check. Scale remains
an unverified model estimate; the path follows the reconstructed camera and does
not establish a vehicle axle or mounting geometry. Side-camera path heading
follows travel direction, including heading carried through stopped intervals.

Output must be outside this checkout and is always labelled unvalidated. A
surface export, like the sparse and stereo exports, needs source and novel-view
visual comparison before it is useful. A separately reconstructed observed
triangle mesh may instead be selected with the viewer's `map.surface` contract;
see [viewer documentation](../../viewer/README.md). Local MP4 capture is available
through `tools/capture_preview.py`, and does not itself validate the geometry.


### Preserve a measured fixed-rig scale

The default sparse export estimates a scale from telemetry. For a reconstruction
whose scale is already constrained by a fixed camera rig, use
`--scale-mode preserve-rig --rig-scale-provenance "$PRIVATE_RECEIPT"` with
`sparse_export.py`. This applies scale **1**, retains the telemetry scale estimate
only as a diagnostic, and keeps metric accuracy explicitly unvalidated. Camera
path orientation and origin still change for display. It is a sparse preview,
not proof of a calibrated six-camera vehicle or complete road geometry.

The private receipt must contain `format: "dashsplat-fixed-rig-scale-v1"`,
`units: "meters"`, `fit_telemetry_used: false`, a nonempty
`fixed_rig_scale_source` describing how the **upstream rig** got metre units,
`fixed_rig_sha256`, and `model_sha256`: SHA-256 hashes for all five binary files
`cameras.bin`, `images.bin`, `points3D.bin`, `rigs.bin`, and `frames.bin`.
`fit_telemetry_used` refers to this reconstruction's optimization, not the rig's
upstream calibration. The exporter validates all model hashes. The declaration
records provenance; it does not itself validate the baseline or sensor timing.

`stereo_preview.py` accepts these preserved units, verifies the same model
hashes, and rejects a reference path that rescales the model. All other stereo
mask, geometry-quality and private-output requirements remain in force.
