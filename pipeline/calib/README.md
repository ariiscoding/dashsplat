# Six-camera calibration

From six dashcam streams and telemetry, fit candidate per-camera optics and a rig, then test disjoint frame subsets and a visual-only segment. The original Model 3 drive's historical results remain in [REPORT.md](REPORT.md); they are not another vehicle's calibration.

Every run now requires `CALIB_CONFIG=/absolute/private/config.json`. There is no implicit vehicle profile. The historical inputs are available only with the explicit choice `CALIB_PROFILE=legacy-model3`, which must not be combined with `CALIB_CONFIG`. A Model X run must supply its own masks, nominal camera seeds, uncertainty assumptions and windows. Keep real per-run values and all generated imagery/geometry outside the repository.

On anomastudio, run from the Reality Splat root:

```sh
# Once: C++17 toolchain, Ceres sparse CPU backend and CMake.
brew install ceres-solver cmake
# Uses the project's existing Python 3.12, NumPy, SciPy and OpenCV.
CALIB_CONFIG=/absolute/private/config.json bash pipeline/calib/run.sh
```

The default data/output root is `$HOME/dev/reality-splat`; override with `RS`. `CALIB_CODE_DIR` can point to this checkout's `pipeline/calib`, and `PYTHON` to an existing CPU environment, while `RS` remains private. Inputs: `data/drive/{frames,cams,meta.json,timeline.npz}`. Intermediates and compiled solver: `work/calib/`. A fresh workspace is required when config, mask bytes or ingested clock/frame manifests change. `config-binding.json` and `frame-binding.json` prevent silently reusing old caches. The final products are candidate `calib/rig.json`, masks, a report and debug images; generation is not automatic acceptance. No neural weights or GPU are used. BA defaults to 14 threads; override with `BA_THREADS`. Redirect logs to the private run directory because upstream status/report output includes fitted parameters.

For a bounded first attempt, invoke `features.py` and then `solve.py all` with the same environment. Do not invoke the full `run.sh` until the ground ROI and visual-scale window are configured and those stages are authorized. `ground: null` explicitly disables ground measurement. `python solve.py scale` is rejected: only `scale.py` zeroes telemetry poses and reconstructs velocities visually for the blind scale check.

## Per-run JSON contract

The format is `dashsplat-calibration-config-v1`. Every field below is required; `ground` may be null. No Model X camera values are bundled. The synthetic fixture in `test_calibration_config.py` demonstrates the structure without representing a physical vehicle.

| Field | Meaning |
|---|---|
| `vehicle` | `{model, year, hardware}`; identification, not calibration evidence |
| `provenance` | Nonempty description of seed sources and their limitations |
| `cameras` | Exactly `front`, `back`, `left_pillar`, `right_pillar`, `left_repeater`, `right_repeater` |
| Each camera | `native_size:[width,height]`, `mask:{path,sha256}`, `feature_scale`, `yaw_deg`, `pitch_deg`, `position_m:[x,y,z]`, `focal_px:[fx,fy]`, `principal_point_px:[cx,cy]`, `distortion:[k1,k2,k3,k4]`, `time_offset_s`, `readout_s`, `prior_sigma:[16 values]` |
| `selection` | `windows:[{start_s,end_s,spacing_m,role}]`, `min_speed_mps`, `max_clock_delta_s`; role is `train` or `visual_scale` |
| `trajectory_prior` | `sigma:[rx,ry,rz,x,y,z]`, `motion_forward:[constant_m,fraction_distance]`, `motion_lateral:[constant_m,fraction_distance]` |
| `ground` | Null, or `{camera,x_range_m:[lo,hi,count],y_range_m:[lo,hi,count],z_range_m:[lo,hi,count],max_pair_distance_m,min_score,min_prominence,max_abs_height_m,min_valid_samples}` |
| `alignment` | `{rear_overhang_bound_m,wheelbase_m,bound_provenance}`; either dimension may be null; wheelbase is recorded context, not an added residual |

Camera prior sigma order is `[fx,fy,cx,cy,k1,k2,k3,k4,rx,ry,rz,x,y,z,time_offset,readout]`. Focals/centres use native pixels; rotation corrections use radians, positions metres and timing seconds. Nominal yaw is positive left, pitch positive up, with the original camera-to-vehicle basis. Ground coordinates are the original preliminary vehicle frame. A body-envelope bound is an explicit conditional assumption, not a camera mounting measurement; null leaves it disabled.

Windows are chronological, nonoverlapping and half-open. Exactly one contiguous `visual_scale` window is supported by the unchanged blind initializer, and it should have suitable near-straight motion. It is optional for the initial training solve. Native `(clip, PTS)` identities are deduplicated before alternating A/B assignment and bound in order, preventing cross-role image reuse. A/B remain same-scene repeatability, not independent calibration truth. Clock matching tolerance does not certify hardware exposure synchrony.

Masks must be explicit native-size binary 0/255 PNGs with verified hashes. No historical polygon is loaded for configured runs. Feature extraction uses explicit rounded output dimensions and transports pixel centres back to native COLMAP coordinates exactly: `(xy_resized + 0.5) / [sx,sy]`. Configured ground sweeps require complete four-tap mask support, using the same supported grid samples across every tested height; insufficient support leaves height unavailable. A body mask alone does not certify semantic road identity.

## Preserved solver policy and limits

`ba.cpp` and the RootSIFT/track assembly/staged optimization schedule are unchanged. The original C++ numerical restrictions are recorded in every binding: focal bounds are 0.48–1.75 times the supplied seed, the fx−fy prior sigma is 0.014 times seed fx, clock/readout bounds are ±0.035/±0.028 seconds, k3/k4 and front k2 stay fixed at zero, and front offset is the timing reference. These are algorithm restrictions, not measured Model X uncertainties. They make the choice and provenance of coarse per-camera seeds material.

Saved scenes include the config hash and a lens-domain audit. Configured delivery refuses observed-domain inverse/forward failure, nonmonotonic radial support, invalid fixed coefficients or focal values on the declared bounds. Numerical closure uses a 0.001 px tolerance; this is a numerical consistency check, not an accuracy claim. Generated reports use actual window/count/bound results and never assert that visual inspection or metric validation succeeded without evidence.

Planar motion, narrow overlap, timing errors, no-slip assumptions and speed-reference ambiguity can leave mounting dimensions or lens parameters weakly identified. Broad nominal priors and official body dimensions permit an attempt; they do not establish a calibrated six-camera rig. A failed stage remains evidence and does not trigger an automatic alternate seed or model.

1. `features.py` samples moving windows on the shared clock, masks bodywork and builds RootSIFT tracks across cameras and time. Split-only pairs restore sequential coverage when every other keyframe is removed.
2. `solve.py` initializes metric points and runs `ba.cpp`, maximizing image consistency while allowing small 6-DoF corrections to the telemetry trajectory. The same solver fits two independent image subsets.
3. `ground.py` and `align.py` use the configured masked photometric sweep, vehicle heading from translation, lateral centre from the side mounts, and axle location from turns subject to the explicitly configured rear-overhang assumption.
4. `scale.py` freezes the rig, discards telemetry poses and speeds, and reconstructs the configured held-out departure twice from arbitrary initial spacings. Telemetry is only the comparison standard, not a scale input to those solves. Exclusion from this fit does not erase any earlier development use of the footage.
5. `deliver.py` writes the PLAN schema, native-resolution fit and uncertainty tables, masked rectifications, and cross-lens overlays with the target lens excluded from triangulation.
