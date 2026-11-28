"""Drive-local fixed-rig checks with explicit, isolated calibration bindings.

No model-specific seeds or physical priors are generated. The installed camera
blocks are fixed during verification; placeholder sigmas never fit those blocks.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.calib.calibration_config import CAMERA_NAMES, FORMAT, validate_config


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verification_inputs(baseline_path, refit_config=None):
    """Bind external verifier inputs before considering a stage cache hit."""
    baseline = Path(baseline_path).expanduser().resolve(strict=True)
    result = dict(baseline_path=str(baseline), baseline_sha256=digest(baseline))
    if refit_config is not None:
        path = Path(refit_config).expanduser().resolve(strict=True)
        config = validate_config(json.loads(path.read_text()))
        if config.get("purpose", "self_calibration") != "self_calibration":
            raise ValueError("refit requires self-calibration priors")
        masks = {}
        for camera in config["cameras"].values():
            mask = Path(camera["mask"]["path"]).resolve(strict=True)
            actual = digest(mask)
            if actual != camera["mask"]["sha256"]:
                raise ValueError("refit mask bytes differ from explicit configuration")
            masks[str(mask)] = actual
        result.update(refit_config_path=str(path), refit_config_sha256=digest(path),
                      refit_mask_sha256=masks)
    return result


def require_disjoint_selection(panels, training):
    """No native exposure may appear in two selected rows or purposes."""
    seen = [set() for _ in CAMERA_NAMES]
    for frame in [f for panel in panels for f in panel] + list(training):
        if len(frame["native_ids"]) != len(CAMERA_NAMES):
            raise ValueError("selected frame lacks six native identities")
        for ci, native in enumerate(frame["native_ids"]):
            identity = (native["clip"], native["pts"])
            if identity in seen[ci]:
                raise ValueError("native exposure reused between selected rows/panels/purposes")
            seen[ci].add(identity)


def normalize_frames(frames, data, purpose):
    """Resolve each selected row against native metadata before any pixel read."""
    data = Path(data)
    tables = {name: {r["n"]: r for r in json.loads(
        (data / "cams" / (name + ".json")).read_text())} for name in CAMERA_NAMES}
    frames = copy.deepcopy(frames)
    if len(frames) < 3 or any(b["t"] <= a["t"] for a, b in zip(frames, frames[1:])):
        raise ValueError("a context needs at least three increasing frame times")
    role = "visual_scale" if purpose == "fixed_rig_verification" else "train"
    seen = [set() for _ in CAMERA_NAMES]
    groups = {}
    for frame in frames:
        if not np.isfinite([frame["t"], frame["yaw"], *frame["xy"], *frame["dt"]]).all():
            raise ValueError("nonfinite selected-frame metadata")
        if len(frame["ns"]) != 6 or len(frame["dt"]) != 6:
            raise ValueError("six native exposures are required")
        native = []
        for ci, name in enumerate(CAMERA_NAMES):
            row = tables[name][frame["ns"][ci]]
            identity = (row["clip"], row["pts"])
            if identity in seen[ci]:
                raise ValueError("duplicate native exposure in context")
            seen[ci].add(identity)
            delta = row["t"] - frame["t"]
            if abs(delta) > .021 or not np.isclose(delta, frame["dt"][ci], atol=1e-10, rtol=0):
                raise ValueError("selected exposure clock does not match native metadata")
            native.append(dict(clip=row["clip"], pts=row["pts"]))
        if "native_ids" in frame and frame["native_ids"] != native:
            raise ValueError("selected native identity does not match frame table")
        frame["native_ids"] = native
        frame["role"] = role
        old_segment = 0 if purpose == "fixed_rig_verification" else frame["seg"]
        frame["seg"] = groups.setdefault(old_segment, len(groups))
    windows = []
    for segment in range(len(groups)):
        times = [f["t"] for f in frames if f["seg"] == segment]
        windows.append(dict(start_s=times[0], end_s=float(np.nextafter(times[-1], np.inf)),
                            spacing_m=1., role=role))
    if any(a["end_s"] > b["start_s"] for a, b in zip(windows, windows[1:])):
        raise ValueError("selected temporal groups overlap or are unordered")
    return frames, windows


def build_config(spec, data, masks, windows, purpose, explicit_config=None):
    """Construct a private run config; refitting still requires user priors."""
    data, masks = Path(data), Path(masks)
    meta = json.loads((data / "meta.json").read_text())
    if set(spec) != set(CAMERA_NAMES):
        raise ValueError("six fixed cameras are required")
    if purpose == "self_calibration":
        if explicit_config is None:
            raise ValueError("refit requires an explicit CALIB_CONFIG with vehicle-specific priors")
        config = validate_config(copy.deepcopy(explicit_config))
        if config.get("purpose", "self_calibration") != "self_calibration":
            raise ValueError("refit requires a self-calibration configuration")
        config["selection"]["windows"] = windows
        config["provenance"] += "; runner-selected disjoint training windows bound in context"
    elif purpose == "fixed_rig_verification":
        cameras = {}
        for name in CAMERA_NAMES:
            s = spec[name]
            if s["model"] != "OPENCV_FISHEYE":
                raise ValueError("fixed-rig checker supports OPENCV_FISHEYE only")
            p = np.asarray(s["params"], float)
            T = np.asarray(s["T_ego_cam"], float)
            if p.shape != (8,) or T.shape != (4, 4) or not np.isfinite(p).all() or not np.isfinite(T).all():
                raise ValueError("invalid supplied fixed camera")
            if not np.allclose(T[3], [0, 0, 0, 1]) or not np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(T[:3,:3]), 1., atol=1e-6):
                raise ValueError("supplied camera transform is not proper SE(3)")
            mask = masks / (name + ".png")
            cameras[name] = dict(native_size=[s["width"], s["height"]],
                mask=dict(path=str(mask.resolve()), sha256=digest(mask)),
                feature_scale=.72 if name == "front" else 1.,
                yaw_deg=0., pitch_deg=0., position_m=T[:3,3].tolist(),
                focal_px=p[:2].tolist(), principal_point_px=p[2:4].tolist(),
                distortion=p[4:].tolist(), time_offset_s=s["time_offset_s"],
                readout_s=s["rs_readout_s"], prior_sigma=[1.]*16)
        config = dict(format=FORMAT, purpose=purpose,
            vehicle=dict(model="supplied fixed rig", year=None, hardware="supplied"),
            provenance="Fixed installed camera blocks only; unit placeholder sigmas do not fit optics or mounts; no physical calibration claim",
            cameras=cameras, selection=dict(windows=windows, min_speed_mps=0., max_clock_delta_s=.021),
            trajectory_prior=dict(sigma=[1.]*6, motion_forward=[1.,0.], motion_lateral=[1.,0.]),
            ground=None, alignment=dict(rear_overhang_bound_m=None, wheelbase_m=None,
                                       bound_provenance="Disabled for fixed-rig verification"))
    else:
        raise ValueError("unknown context purpose")
    for name in CAMERA_NAMES:
        if config["cameras"][name]["native_size"] != meta["sizes"][name]:
            raise ValueError("context native size mismatch")
    return validate_config(config)


def write_context(root, source_root, masks, spec, frames, purpose, explicit_config=None):
    """Create a fresh context. Never reuse or erase another panel's cache."""
    root, source_root = Path(root), Path(source_root).resolve()
    if any(root.iterdir()):
        raise ValueError("verification context must be empty")
    data = source_root / "data/drive"
    frames, windows = normalize_frames(frames, data, purpose)
    config = build_config(spec, data, masks, windows, purpose, explicit_config)
    (root / "data").mkdir()
    (root / "data/drive").symlink_to(data, target_is_directory=True)
    config_path = root / "calibration-config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    request = dict(format="dashsplat-bound-calibration-context-v1", purpose=purpose,
                   spec=spec, frames=frames, config_sha256=digest(config_path),
                   calibration_accepted=False, rig_accepted=False)
    path = root / "request.json"
    path.write_text(json.dumps(request, indent=2) + "\n")
    return path
