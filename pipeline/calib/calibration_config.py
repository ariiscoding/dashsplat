"""Explicit vehicle/run inputs for the unchanged upstream calibration solver.

No vehicle profile is selected implicitly. CALIB_CONFIG points to a per-run JSON;
CALIB_PROFILE=legacy-model3 is the only way to request the historical constants.
"""

from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import json
import math
import os

CAMERA_NAMES = (
    "front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"
)
FORMAT = "dashsplat-calibration-config-v1"
UPSTREAM_SOLVER_POLICY = {
    "lens": "theta * (1 + k1*theta^2 + k2*theta^4), native half-pixel coordinates",
    "focal_seed_bound_multipliers": [0.48, 1.75],
    "fx_minus_fy_sigma_over_seed_fx": 0.014,
    "time_offset_bound_s": [-0.035, 0.035],
    "readout_bound_s": [-0.028, 0.028],
    "fixed_distortion_indices": [2, 3],
    "front_fixed_distortion_indices": [1, 2, 3],
    "front_timing_reference": True,
    "physical_uncertainty_or_calibration_claim": False,
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(value, name, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0 or nonnegative and value < 0:
        raise ValueError(f"{name} is outside its allowed domain")
    return value


def _vector(value, n, name, **kwargs):
    if not isinstance(value, list) or len(value) != n:
        raise ValueError(f"{name} must contain {n} values")
    for x in value:
        _number(x, name, **kwargs)


def validate_config(data):
    """Validate explicit inputs without opening frames, masks or telemetry."""
    d = copy.deepcopy(data)
    if d.get("format") != FORMAT:
        raise ValueError("unsupported calibration config format")
    if not isinstance(d.get("vehicle"), dict) or not all(
        k in d["vehicle"] for k in ("model", "year", "hardware")
    ):
        raise ValueError("vehicle identity is required")
    if not isinstance(d.get("provenance"), str) or not d["provenance"].strip():
        raise ValueError("describe the provenance and limitations of the nominal inputs")
    if set(d.get("cameras", {})) != set(CAMERA_NAMES):
        raise ValueError("exactly the six named camera records are required")
    for name in CAMERA_NAMES:
        c = d["cameras"][name]
        size = c["native_size"]
        _vector(size, 2, f"{name}.native_size", positive=True)
        if any(type(v) is not int for v in size):
            raise ValueError("native dimensions must be integers")
        _number(c["feature_scale"], "feature_scale", positive=True)
        if c["feature_scale"] > 1:
            raise ValueError("feature_scale must not upscale the source")
        for key in ("yaw_deg", "pitch_deg", "time_offset_s", "readout_s"):
            _number(c[key], f"{name}.{key}")
        _vector(c["position_m"], 3, "position_m")
        _vector(c["focal_px"], 2, "focal_px", positive=True)
        _vector(c["principal_point_px"], 2, "principal_point_px")
        if not all(0 < p < size[i] for i, p in enumerate(c["principal_point_px"])):
            raise ValueError("principal point must lie inside the native image")
        _vector(c["distortion"], 4, "distortion")
        if c["distortion"][2:] != [0, 0] or (name == "front" and c["distortion"][1] != 0):
            raise ValueError("fixed upstream distortion coefficients must be zero")
        _vector(c["prior_sigma"], 16, "prior_sigma", positive=True)
        if abs(c["time_offset_s"]) > 0.035 or abs(c["readout_s"]) > 0.028:
            raise ValueError("timing seed is outside the declared upstream bounds")
        if name == "front" and c["time_offset_s"] != 0:
            raise ValueError("front time offset is the fixed upstream timing reference")
        mask = c["mask"]
        if not isinstance(mask.get("path"), str) or not Path(mask["path"]).is_absolute():
            raise ValueError("mask path must be absolute")
        sha = mask.get("sha256", "")
        if not isinstance(sha, str) or len(sha) != 64 or any(x not in "0123456789abcdef" for x in sha):
            raise ValueError("mask requires a lowercase SHA256")
    selection = d["selection"]
    _number(selection["min_speed_mps"], "min_speed_mps", nonnegative=True)
    _number(selection["max_clock_delta_s"], "max_clock_delta_s", positive=True)
    windows = selection["windows"]
    if not isinstance(windows, list) or not windows:
        raise ValueError("at least one explicit selection window is required")
    for w in windows:
        _number(w["start_s"], "start_s", nonnegative=True)
        _number(w["end_s"], "end_s", positive=True)
        _number(w["spacing_m"], "spacing_m", positive=True)
        if w["start_s"] >= w["end_s"] or w["role"] not in ("train", "visual_scale"):
            raise ValueError("invalid window bounds or purpose")
    ordered = sorted(windows, key=lambda w: w["start_s"])
    if windows != ordered:
        raise ValueError("configured windows must be in chronological order")
    if any(a["end_s"] > b["start_s"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("selection windows must be disjoint")
    purpose = d.get("purpose", "self_calibration")
    if purpose not in ("self_calibration", "fixed_rig_verification"):
        raise ValueError("unknown calibration purpose")
    if purpose == "self_calibration" and not any(w["role"] == "train" for w in windows):
        raise ValueError("a training window is required")
    if purpose == "fixed_rig_verification" and (len(windows) != 1 or windows[0]["role"] != "visual_scale" or d["ground"] is not None):
        raise ValueError("fixed-rig verification requires one scale window and no ground fit")
    if sum(w["role"] == "visual_scale" for w in windows) > 1:
        raise ValueError("the upstream blind-scale entry supports one contiguous scale window")
    t = d["trajectory_prior"]
    _vector(t["sigma"], 6, "trajectory sigma", positive=True)
    for k in ("motion_forward", "motion_lateral"):
        _vector(t[k], 2, k, nonnegative=True)
        _number(t[k][0], k, positive=True)
    a = d["alignment"]
    for key in ("rear_overhang_bound_m", "wheelbase_m"):
        if a[key] is not None:
            _number(a[key], key, positive=True)
    if not isinstance(a["bound_provenance"], str) or not a["bound_provenance"].strip():
        raise ValueError("alignment bound provenance is required, even when disabled")
    if d["ground"] is not None:
        g = d["ground"]
        if g["camera"] not in CAMERA_NAMES:
            raise ValueError("unknown ground camera")
        for key in ("x_range_m", "y_range_m", "z_range_m"):
            _vector(g[key], 3, key)
            lo, hi, n = g[key]
            if lo >= hi or type(n) is not int or n < 3:
                raise ValueError("ground ranges require [lower, upper, integer count>=3]")
        for key in ("max_pair_distance_m", "min_score", "min_prominence", "max_abs_height_m"):
            _number(g[key], key, positive=True)
        if type(g["min_valid_samples"]) is not int or g["min_valid_samples"] < 3:
            raise ValueError("ground min_valid_samples must be an integer >=3")
    return d


@dataclass(frozen=True)
class CalibrationConfig:
    data: dict
    sha256: str
    source: str
    legacy: bool = False

    def role(self, frame):
        seg = frame["seg"]
        if type(seg) is not int or not 0 <= seg < len(self.data["selection"]["windows"]):
            raise ValueError("frame has no configured window")
        role = self.data["selection"]["windows"][seg]["role"]
        if frame.get("role", role) != role:
            raise ValueError("frame purpose conflicts with configured window")
        return role


def _legacy_data():
    # Historical public Model 3 inputs, reachable only by explicit profile choice.
    focals = [3639, 460, 810, 810, 820, 820]
    positions = [[1.94, 0, 1.31], [-.89, 0, .82], [1.12, .85, 1.15],
                 [1.12, -.85, 1.15], [2.53, .88, .79], [2.53, -.88, .79]]
    windows = [(0, 4, .7), (82, 94, .85), (95, 104, 1.05),
               (104.1, 111.4, 1.15), (318.5, 325, 1.7), (231.6, 235.4, .85)]
    cams = {}
    for i, name in enumerate(CAMERA_NAMES):
        sig = [focals[i]*.35]*2 + [35, 35, .25, .08, .01, .01, .25, .25, .35, .25, .12, .15, .01, .008]
        cams[name] = dict(native_size=None, mask=None, feature_scale=.72 if i == 0 else 1.,
                          yaw_deg=[0, 180, 64, -64, 148, -148][i],
                          pitch_deg=[-3, -32, -5, -5, -5, -5][i], position_m=positions[i],
                          focal_px=[focals[i]]*2, principal_point_px=None,
                          distortion=[0]*4, time_offset_s=0., readout_s=0., prior_sigma=sig)
    return dict(format=FORMAT, vehicle=dict(model="legacy Model 3", year=None, hardware=None),
                cameras=cams, provenance="Explicit historical upstream profile; not Model X calibration",
                selection=dict(windows=[dict(start_s=a, end_s=b, spacing_m=s,
                    role="visual_scale" if i == 5 else "train") for i, (a,b,s) in enumerate(windows)],
                    min_speed_mps=.5, max_clock_delta_s=.02),
                trajectory_prior=dict(sigma=[.035,.035,.013,.28,.28,.45],
                    motion_forward=[.018,.016], motion_lateral=[.018,.008]),
                ground=dict(camera="back",x_range_m=[-8.5,-2.4,68],y_range_m=[-1.2,1.2,33],
                    z_range_m=[-.36,.36,73],max_pair_distance_m=3.5,min_score=.29,
                    min_prominence=.20,max_abs_height_m=.35,min_valid_samples=3),
                alignment=dict(rear_overhang_bound_m=.977,wheelbase_m=None,
                    bound_provenance="Historical upstream Model 3 bound"))


def load_calibration_config(path=None, profile=None):
    path = path if path is not None else os.environ.get("CALIB_CONFIG")
    profile = profile if profile is not None else os.environ.get("CALIB_PROFILE")
    if path and profile:
        raise ValueError("choose CALIB_CONFIG or CALIB_PROFILE, not both")
    if path:
        p = Path(path).expanduser().resolve()
        data = validate_config(json.loads(p.read_text()))
        return CalibrationConfig(data, digest(p), str(p))
    if profile != "legacy-model3":
        raise ValueError("CALIB_CONFIG is required; legacy inputs require CALIB_PROFILE=legacy-model3")
    data = _legacy_data()
    sha = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return CalibrationConfig(data, sha, "explicit:legacy-model3", True)


def bind_workspace(config, work, data, create=False):
    """Refuse cache reuse across configs or ingested clock/frame manifests."""
    work, data = Path(work), Path(data)
    if not config.legacy and digest(config.source) != config.sha256:
        raise ValueError("calibration configuration changed after loading")
    inputs = [data / "meta.json", data / "timeline.npz"] + [data / "cams" / f"{c}.json" for c in CAMERA_NAMES]
    record = dict(format="dashsplat-calibration-input-binding-v1", config_sha256=config.sha256,
                  config_source=config.source, explicit_legacy=config.legacy,
                  upstream_solver_policy=UPSTREAM_SOLVER_POLICY,
                  ingested_metadata_sha256={str(p.resolve()): digest(p) for p in inputs})
    if not config.legacy:
        record["mask_sha256"] = {}
        for camera in CAMERA_NAMES:
            mask = config.data["cameras"][camera]["mask"]
            if digest(mask["path"]) != mask["sha256"]:
                raise ValueError(f"{camera}: configured mask bytes changed")
            record["mask_sha256"][str(Path(mask["path"]).resolve())] = mask["sha256"]
    path = work / "config-binding.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("calibration workspace belongs to different config or ingested metadata")
    elif not create:
        raise ValueError("run feature preparation with this config before loading a scene")
    else:
        if work.exists() and any(p.name != "build" for p in work.iterdir()):
            raise ValueError("unbound calibration cache: use a fresh workspace")
        work.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(record, f, indent=2)
        with (work / "effective-config.json").open("x") as f:
            json.dump(config.data, f, indent=2)
    return record


def bind_frames(config, work, frames, create=False):
    """Bind ordered exposures and reject native reuse across train/A/B/scale."""
    seen = [set() for _ in CAMERA_NAMES]
    for frame in frames:
        config.role(frame)
        if len(frame["ns"]) != 6 or len(frame["native_ids"]) != 6:
            raise ValueError("each keyframe requires six native identities")
        for c, native in enumerate(frame["native_ids"]):
            ident = (native["clip"], native["pts"])
            if ident in seen[c]:
                raise ValueError("native exposure repeated across calibration keyframes")
            seen[c].add(ident)
    sha = hashlib.sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest()
    record = dict(config_sha256=config.sha256, ordered_frames_sha256=sha,
                  frames=len(frames), native_exposures=6*len(frames))
    path = Path(work) / "frame-binding.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("ordered native frame identities differ from the cached selection")
    elif create:
        with path.open("x") as f:
            json.dump(record, f, indent=2)
    else:
        raise ValueError("missing ordered frame binding")
    return record
