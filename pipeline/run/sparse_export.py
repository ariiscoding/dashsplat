"""Export measured COLMAP feature points to the local viewer, without an ego rig.

This is a diagnostic sparse reconstruction, not trained Gaussian geometry. The
display trajectory follows a reconstructed camera, not the vehicle axle. All
derived poses, scale estimates and scene files belong in a private output root.
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

try:
    from .quality import audit_reconstruction, quality_summary
except ImportError:
    from quality import audit_reconstruction, quality_summary


def _write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2))
    path.chmod(0o600)


def _write_ply(path, xyz, rgb, sigma):
    names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1",
             "rot_2", "rot_3", "opacity", "f_dc_0", "f_dc_1", "f_dc_2"]
    rows = np.zeros((len(xyz), len(names)), dtype="<f4")
    rows[:, :3] = xyz
    rows[:, 3:6] = np.log(sigma[:, None])
    rows[:, 6] = 1
    rows[:, 10] = np.log(0.85 / 0.15)
    rows[:, 11:14] = (rgb / 255.0 - 0.5) / 0.28209479177387814
    header = "ply\nformat binary_little_endian 1.0\n"
    header += f"element vertex {len(rows)}\n"
    header += "".join(f"property float {name}\n" for name in names)
    header += "end_header\n"
    with path.open("wb") as out:
        out.write(header.encode("ascii"))
        out.write(rows.tobytes())
    path.chmod(0o600)


def fixed_rig_scale_receipt(model_dir, receipt_file):
    """Verify a private declaration bound to a complete fixed-rig reconstruction.

    Hashes establish provenance, not calibration accuracy. Metres are inherited
    from the declared frozen rig; independent physical validation remains needed.
    """
    checkout = Path(__file__).resolve().parents[2]
    if not isinstance(model_dir, (str, Path)) or receipt_file is None:
        raise ValueError("preserve-rig scale requires a model directory and private rig-scale receipt")
    model = Path(model_dir).expanduser().resolve()
    receipt = Path(receipt_file).expanduser().resolve()
    if any(p == checkout or checkout in p.parents for p in (model, receipt)):
        raise ValueError("rig-scale inputs must remain outside the source checkout")
    data = json.loads(receipt.read_text())
    if (not isinstance(data, dict) or data.get("format") != "dashsplat-fixed-rig-scale-v1"
            or data.get("units") != "meters" or data.get("fit_telemetry_used") is not False):
        raise ValueError("rig-scale receipt must declare fixed-rig metre units without fit telemetry")
    scale_source = data.get("fixed_rig_scale_source")
    if not isinstance(scale_source, str) or not scale_source.strip():
        raise ValueError("rig-scale receipt must state the upstream source of metre scale")
    digest = data.get("fixed_rig_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("rig-scale receipt needs the frozen rig SHA-256")
    names = {"cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"}
    hashes = data.get("model_sha256")
    if not isinstance(hashes, dict) or set(hashes) != names:
        raise ValueError("rig-scale receipt must bind all five binary reconstruction files")
    for name in sorted(names):
        path = (model / name).resolve()
        if model not in path.parents or not path.is_file():
            raise ValueError("rig-scale model files must stay inside the private model directory")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[name] != actual:
            raise ValueError("rig-scale receipt does not match the reconstruction")
    return dict(receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
                fixed_rig_sha256=digest, model_sha256=hashes, units="meters",
                fit_telemetry_used=False, fixed_rig_scale_source=scale_source,
                accuracy_validated=False)


def export_scene(reconstruction, drive_dir, image_times, output_dir, diagnostic=False,
                 scale_mode="telemetry", rig_scale_provenance=None):
    """Return a summary; image_times maps COLMAP image names to front-clock seconds.

    Camera folders must have their native camera names, e.g. front/000001.jpg.
    Input is a pycolmap.Reconstruction or a path to one. Never copies source
    photographs, GPS coordinates or a guessed factory rig into the viewer scene.
    """
    if scale_mode not in ("telemetry", "preserve-rig"):
        raise ValueError("scale_mode must be telemetry or preserve-rig")
    if scale_mode != "preserve-rig" and rig_scale_provenance is not None:
        raise ValueError("rig-scale receipt requires preserve-rig mode")
    rig_scale = (fixed_rig_scale_receipt(reconstruction, rig_scale_provenance)
                 if scale_mode == "preserve-rig" else None)
    out = Path(output_dir).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if out == checkout or checkout in out.parents:
        raise ValueError("sparse scene output must be outside the source checkout")
    if (out / "map.json").exists():
        raise FileExistsError(f"refusing to replace existing scene: {out}")
    if isinstance(reconstruction, (str, Path)):
        import pycolmap
        reconstruction = pycolmap.Reconstruction(str(reconstruction))
    quality = audit_reconstruction(reconstruction, image_times, Path(drive_dir) / "timeline.npz")
    if quality["status"] == "failed" and not diagnostic:
        raise ValueError("reconstruction quality checks failed; use --diagnostic only to inspect rejected geometry: "
                         + "; ".join(quality["reasons"]))
    images = [im for im in reconstruction.images.values()
              if im.has_pose and im.name in image_times]
    counts = Counter(Path(im.name).parts[0] for im in images)
    if not counts:
        raise ValueError("no registered images with known timestamps")
    reference = "front" if counts.get("front", 0) >= 6 else counts.most_common(1)[0][0]
    frames = sorted((im for im in images if Path(im.name).parts[0] == reference),
                    key=lambda im: image_times[im.name])
    if len(frames) < 6:
        raise ValueError("sparse preview needs at least six registered reference frames")
    times = np.asarray([image_times[im.name] for im in frames], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("reference timestamps must be finite and strictly increasing")
    centers = np.asarray([im.projection_center() for im in frames])
    if not np.isfinite(centers).all():
        raise ValueError("non-finite reconstructed camera centres")

    # Give every lens one vote for up, so a frequently registered lens cannot
    # dominate. This establishes a viewing convention, not measured road attitude.
    ups = []
    for camera in counts:
        normals = [-im.cam_from_world().rotation.matrix()[1] for im in images
                   if Path(im.name).parts[0] == camera]
        ups.append(np.median(normals, axis=0))
    up = np.median(ups, axis=0)
    if np.linalg.norm(up) < 1e-8:
        raise ValueError("registered cameras disagree on a usable viewing up direction")
    up /= np.linalg.norm(up)
    _, spread, axes = np.linalg.svd(centers - centers.mean(axis=0), full_matrices=False)
    orientation = "mean camera-up direction; road attitude unvalidated"
    if spread[1] > 0.15 * spread[0] and abs(axes[-1] @ up) > 0.75:
        up = axes[-1] * np.sign(axes[-1] @ up)
        orientation = "reconstructed camera-path plane; road attitude unvalidated"
    forward = centers[-1] - centers[0]
    forward -= up * (forward @ up)
    if np.linalg.norm(forward) < 1e-8:
        raise ValueError("reference camera path has no recoverable translation")
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    rotation = np.asarray([forward, left, up])

    with np.load(Path(drive_dir) / "timeline.npz") as timeline:
        tt = timeline["t"]
        speed = np.maximum(timeline["speed"], 0)
        if times[0] < tt[0] - 0.1 or times[-1] > tt[-1] + 0.1:
            raise ValueError("reference camera timestamps lie outside ingested telemetry")
        odo = np.r_[0, np.cumsum(np.diff(tt) * (speed[:-1] + speed[1:]) * 0.5)]
        distances = np.interp(times, tt, odo)
    # Compare multi-frame path lengths, then use a robust median. A disagreement
    # rejects metric labelling instead of giving arbitrary SfM units a metre label.
    visual_odo = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
    stride = min(3, len(frames) - 1)
    vd = visual_odo[stride:] - visual_odo[:-stride]
    td = distances[stride:] - distances[:-stride]
    gaps = np.diff(times)
    continuous = np.asarray([np.max(gaps[i:i + stride]) <= 3
                             for i in range(len(times) - stride)])
    valid = (vd > 1e-8) & (td > 1) & continuous
    ratios = td[valid] / vd[valid]
    scale = 1.0
    scale_status = "arbitrary SfM units"
    scale_dispersion = None
    telemetry_estimate = None
    if len(ratios) >= 3 and distances[-1] - distances[0] >= 5:
        estimate = float(np.median(ratios))
        telemetry_estimate = estimate if np.isfinite(estimate) else None
        scale_dispersion = float(np.median(abs(ratios - estimate)) / estimate)
        if np.isfinite(estimate) and estimate > 0 and scale_dispersion <= 0.25:
            scale = estimate
            scale_status = "telemetry-scaled camera path; metric accuracy unvalidated"
    if rig_scale is not None:
        scale = 1.0
        scale_status = "fixed-rig-derived metre units preserved; metric accuracy unvalidated"
    origin = centers[0]
    path = (centers - origin) @ rotation.T * scale
    pts = [p for p in reconstruction.points3D.values()
           if p.track.length() >= 3 and p.error <= 3 and np.isfinite(p.xyz).all()]
    if len(pts) < 20:
        raise ValueError("fewer than 20 triangulated points pass the sparse preview filter")
    xyz = (np.asarray([p.xyz for p in pts]) - origin) @ rotation.T * scale
    colors = np.asarray([p.color for p in pts], dtype=np.uint8)
    metric = rig_scale is not None or scale_status.startswith("telemetry")
    reach = 150 if metric else max(float(np.linalg.norm(np.ptp(path, axis=0))) * 3, 1)
    keep = cKDTree(path).query(xyz)[0] <= reach
    xyz, colors = xyz[keep], colors[keep]
    if len(xyz) < 20:
        raise ValueError("fewer than 20 reconstructed points lie near the camera path")
    # Small isotropic markers retain the point cloud's holes; there is no dense
    # surface, road plane, model-generated content, or splat optimisation here.
    neighbors = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    unit = 1 if metric else max(float(np.linalg.norm(np.ptp(path, axis=0))) / 40, 1e-3)
    sigma = np.clip(neighbors * 0.3, 0.025 * unit, 0.14 * unit)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (out / "tiles").mkdir(exist_ok=True, mode=0o700)
    time = times - times[0]
    delta = np.gradient(path, time, axis=0)
    yaw = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    drive = dict(fps=float(1 / np.median(np.diff(time))), duration=float(time[-1]),
                 origin=dict(lat=0, lon=0), t=time.tolist(),
                 x=path[:, 0].tolist(), y=path[:, 1].tolist(), z=path[:, 2].tolist(),
                 yaw=yaw.tolist(), speed=np.linalg.norm(delta, axis=1).tolist())
    _write_json(out / "drive.json", drive)
    tiles = []
    cells = np.floor(xyz[:, :2] / (48 * unit)).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    for index in range(len(unique)):
        selected = inverse == index
        points = xyz[selected]
        name = f"points-{index:04d}"
        file = f"tiles/{name}.ply"
        _write_ply(out / file, points, colors[selected], sigma[selected])
        tiles.append(dict(id=name, kind="static", layer="sparse-features", file=file,
                          count=len(points), bbox=np.r_[points.min(0), points.max(0)].tolist(),
                          t_min=0, t_max=float(time[-1])))
    summary = dict(kind="sparse-preview", reference_camera=reference,
                   quality=quality,
                   registered_images_by_camera=dict(counts), reference_frames=len(frames),
                   duration_s=float(time[-1]), points=len(xyz), tiles=len(tiles),
                   scale_status=scale_status, scale_ratio_dispersion=scale_dispersion,
                   scale_mode=scale_mode, scale_applied=float(scale),
                   telemetry_diagnostic_scale=telemetry_estimate, rig_scale=rig_scale,
                   orientation=orientation, calibrated_vehicle_rig=False,
                   representation="triangulated feature points rendered as small isotropic markers",
                   trajectory="reconstructed reference-camera path, not a vehicle axle pose",
                   limitations=["Sparse geometry only; no dense surfaces or trained splats",
                                "Intrinsics and inter-camera poses are experimental",
                                "No held-out rig validation or rolling-shutter correction",
                                "Moving objects may leave reconstruction outliers"])
    _write_json(out / "provenance.json", summary)
    _write_json(out / "map.json", dict(kind="sparse-preview", quality=quality_summary(quality),
                                      t_end=float(time[-1]), tiles=tiles))
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstruction", required=True)
    parser.add_argument("--drive", required=True)
    parser.add_argument("--image-times", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scale-mode", choices=("telemetry", "preserve-rig"), default="telemetry")
    parser.add_argument("--rig-scale-provenance", help="private hash-bound fixed-rig scale receipt")
    parser.add_argument("--diagnostic", action="store_true", help="export failed geometry with explicit quality flags")
    args = parser.parse_args()
    result = export_scene(args.reconstruction, args.drive,
                          json.loads(Path(args.image_times).read_text()), args.out, diagnostic=args.diagnostic,
                          scale_mode=args.scale_mode, rig_scale_provenance=args.rig_scale_provenance)
    print(json.dumps(result, indent=2))
