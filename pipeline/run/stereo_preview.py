"""Experimental CPU temporal stereo using an existing SfM camera solution.

This is a diagnostic point preview. It does not validate a vehicle rig, infer
unseen surfaces, classify moving objects, or train Gaussian splats. All outputs
must remain in an explicitly private directory outside the source checkout.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

try:
    from .sparse_export import _write_json, _write_ply
    from .quality import audit_reconstruction, quality_summary
except ImportError:
    from sparse_export import _write_json, _write_ply
    from quality import audit_reconstruction, quality_summary


def similarity(source, target):
    """Least-squares proper similarity, with a residual for validating alignment."""
    a, b = np.asarray(source), np.asarray(target)
    ac, bc = a.mean(0), b.mean(0)
    u, singular, vh = np.linalg.svd((b - bc).T @ (a - ac) / len(a))
    if singular[0] <= 0 or singular[1] < 1e-6 * singular[0]:
        raise ValueError("camera path is too collinear to recover the display transform")
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u @ vh)
    rotation = (u * signs) @ vh
    scale = (singular * signs).sum() / np.mean(np.sum((a - ac) ** 2, axis=1))
    offset = bc - scale * rotation @ ac
    residual = np.max(np.linalg.norm(a @ rotation.T * scale + offset - b, axis=1))
    return rotation, scale, offset, residual


def pinhole(camera):
    if camera.model_name != "SIMPLE_RADIAL":
        raise ValueError("temporal stereo currently requires a fitted SIMPLE_RADIAL lens")
    f, cx, cy, k = camera.params
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]]), np.array([k, 0, 0, 0, 0.])


def rectify_pair(camera, rotation, translation, size):
    """Use the fitted lens family without approximating a fisheye as pinhole."""
    translation = np.ascontiguousarray(translation.reshape(3, 1))
    rotation = np.ascontiguousarray(rotation)
    if camera.model_name == "RADIAL_FISHEYE":
        f, cx, cy, k1, k2 = camera.params
        k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
        # COLMAP RADIAL_FISHEYE and OpenCV fisheye share the angular
        # polynomial; the two absent higher-order coefficients are zero.
        distortion = np.array([k1, k2, 0., 0.])
        ra, rb, ka, kb, q = cv2.fisheye.stereoRectify(
            k, distortion, k, distortion, size, rotation, translation,
            flags=cv2.fisheye.CALIB_ZERO_DISPARITY, newImageSize=size,
            balance=0.15, fov_scale=1.)
        make_maps = cv2.fisheye.initUndistortRectifyMap
    else:
        k, distortion = pinhole(camera)
        ra, rb, ka, kb, q, _, _ = cv2.stereoRectify(
            k, distortion, k, distortion, size, rotation, translation,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        make_maps = cv2.initUndistortRectifyMap
    maps = [make_maps(k, distortion, r, kk[:, :3], size, cv2.CV_32FC1)
            for r, kk in [(ra, ka), (rb, kb)]]
    return ra, rb, ka, kb, q, maps


def load_allow_mask(root, name, shape):
    """Read an explicit original-pixel allow mask; missing/misaligned masks fail."""
    root = Path(root).resolve()
    relative = Path(name + ".png")
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or root not in path.parents:
        raise ValueError("mask image name must stay inside the mask directory")
    if not path.is_file():
        raise ValueError("missing selected stereo allow mask")
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.dtype != np.uint8 or mask.shape != shape:
        raise ValueError("stereo allow mask must be single-channel uint8 at original image dimensions")
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError("stereo allow mask must contain only 0 and 255")
    return mask


def rectified_allow_mask(mask, maps):
    # Reject interpolation footprints touching excluded source pixels, then the
    # full 5x5 matching block around each rectified sample. These margins do not
    # turn a semantic prediction into proof that the remaining surface is static.
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    warped = cv2.remap(mask.astype(np.float32), *maps, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    safe = (warped >= 255).astype(np.uint8)
    return cv2.erode(safe, np.ones((5, 5), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def stereo_pair(a, b, camera, image_root, metric_scale, masks=None):
    """Triangulate a rectified pair; retain left/right and appearance consistency."""
    first = cv2.imread(str(image_root / a.name))
    second = cv2.imread(str(image_root / b.name))
    if first is None or second is None:
        raise ValueError("missing selected stereo images")
    height, width = first.shape[:2]
    if second.shape != first.shape or (width, height) != (camera.width, camera.height):
        raise ValueError("stereo images do not match fitted camera dimensions")
    allow_masks = None if masks is None else [load_allow_mask(masks, im.name, (height, width)) for im in (a, b)]
    pa, pb = a.cam_from_world().matrix(), b.cam_from_world().matrix()
    rotation = pb[:, :3] @ pa[:, :3].T
    translation = pb[:, 3] - rotation @ pa[:, 3]
    ra, rb, ka, kb, q, maps = rectify_pair(camera, rotation, translation, (width, height))
    if abs(kb[1, 3]) > abs(kb[0, 3]) or abs(kb[0, 3]) < 1e-9:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8), dict(skipped="vertical baseline")
    left = cv2.remap(first, *maps[0], cv2.INTER_LINEAR)
    right = cv2.remap(second, *maps[1], cv2.INTER_LINEAR)
    gl, gr = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right)]
    disparity_count = min(192, (width // 4 // 16) * 16)
    minimum = -disparity_count if kb[0, 3] > 0 else 0

    def match(x, y, low):
        engine = cv2.StereoSGBM_create(minDisparity=low, numDisparities=disparity_count,
            blockSize=5, P1=8 * 25, P2=32 * 25, disp12MaxDiff=1,
            uniquenessRatio=12, speckleWindowSize=120, speckleRange=2,
            preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return engine.compute(x, y).astype(np.float32) / 16

    dl = match(gl, gr, minimum)
    dr = match(gr, gl, -minimum - disparity_count)
    yy, xx = np.indices(dl.shape)
    xr = np.rint(xx - dl).astype(int)
    valid = (dl > minimum) & (xr >= 0) & (xr < width)
    safe = np.clip(xr, 0, width - 1)
    lr = abs(dl + dr[yy, safe])
    valid &= lr <= 1
    valid &= dr[yy, safe] > -minimum - disparity_count
    valid &= abs(gl.astype(float) - gr[yy, safe]) <= 25
    valid &= (maps[0][0] > 8) & (maps[0][0] < width - 8)
    valid &= (maps[0][1] > 8) & (maps[0][1] < height - 8)
    valid &= (maps[1][0][yy, safe] > 8) & (maps[1][0][yy, safe] < width - 8)
    valid &= (maps[1][1][yy, safe] > 8) & (maps[1][1][yy, safe] < height - 8)
    mask_report = {}
    if allow_masks is not None:
        allowed_a, allowed_b = [rectified_allow_mask(mask, remap) for mask, remap in zip(allow_masks, maps)]
        allowed = allowed_a & allowed_b[yy, safe]
        mask_report = dict(masked_consistent_samples=int(np.count_nonzero(valid & ~allowed)),
                           allowed_fraction_a=float(allowed_a.mean()), allowed_fraction_b=float(allowed_b.mean()))
        valid &= allowed
    rectified = cv2.reprojectImageTo3D(dl, q)
    depth = rectified[:, :, 2] * metric_scale
    valid &= np.isfinite(rectified).all(axis=2) & (depth > 2) & (depth < 90)
    # A minimum disparity suppresses distant noise before actual ray-angle checks.
    valid &= abs(dl) >= 3
    valid &= (xx % 2 == 0) & (yy % 2 == 0)
    camera_points = rectified[valid] @ ra
    world = (camera_points - pa[:, 3]) @ pa[:, :3]
    rgb = left[valid, ::-1]
    rays_a = world - a.projection_center()
    rays_b = world - b.projection_center()
    cosine = np.sum(rays_a * rays_b, axis=1) / np.maximum(
        np.linalg.norm(rays_a, axis=1) * np.linalg.norm(rays_b, axis=1), 1e-12)
    angle = np.arccos(np.clip(cosine, -1, 1))
    keep = angle >= np.deg2rad(1.5)
    errors = lr[valid][keep]
    return world[keep], rgb[keep], dict(points=int(keep.sum()),
        median_lr_error_px=float(np.median(errors)) if len(errors) else None, **mask_report)


def run(model_dir, images, sparse_scene, output, camera_name="left_pillar", diagnostic=False, masks=None):
    output = Path(output).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if output == checkout or checkout in output.parents:
        raise ValueError("stereo outputs must remain outside the source checkout")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use an empty private output directory")
    model = pycolmap.Reconstruction(str(model_dir))
    scene = Path(sparse_scene)
    drive = json.loads((scene / "drive.json").read_text())
    provenance = json.loads((scene / "provenance.json").read_text())
    preserved_rig = (provenance.get("scale_mode") == "preserve-rig"
                     and provenance.get("scale_applied") == 1.0
                     and isinstance(provenance.get("rig_scale"), dict)
                     and provenance["rig_scale"].get("units") == "meters")
    if not provenance["scale_status"].startswith("telemetry") and not preserved_rig:
        raise ValueError("stereo depth filtering requires telemetry-scaled or explicitly preserved fixed-rig metre units")
    if preserved_rig:
        expected = provenance["rig_scale"].get("model_sha256", {})
        for name in ("cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"):
            if hashlib.sha256((Path(model_dir) / name).read_bytes()).hexdigest() != expected.get(name):
                raise ValueError("stereo model differs from the fixed-rig scale receipt")
    reference = provenance["reference_camera"]
    frames = sorted([im for im in model.images.values() if im.has_pose and im.name.startswith(reference + "/")], key=lambda im: im.name)
    path = np.column_stack([drive[k] for k in ["x", "y", "z"]])
    if len(frames) != len(path):
        raise ValueError("reference scene camera path does not match the reconstruction")
    clocks = {Path(im.name).name: t for im, t in zip(frames, drive["t"])}
    image_times = {im.name: clocks[Path(im.name).name] for im in model.images.values()
                   if Path(im.name).name in clocks}
    quality = audit_reconstruction(model, image_times)
    inherited = provenance.get("quality", {"status": "unvalidated", "reasons": []})
    quality["source_audit"] = inherited
    quality["reasons"] = list(dict.fromkeys(inherited["reasons"] + quality["reasons"]))
    if inherited["status"] == "failed" or quality["reasons"]:
        quality["status"] = "failed"
    if quality["status"] == "failed" and not diagnostic:
        raise ValueError("stereo source camera geometry failed quality checks; use --diagnostic only to inspect rejected geometry")
    rotate, scale, offset, residual = similarity([im.projection_center() for im in frames], path)
    if residual > 1e-5 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("reference scene does not share the fitted reconstruction geometry")
    if preserved_rig and abs(scale - 1.0) > 1e-7:
        raise ValueError("preserved fixed-rig reference must not rescale the reconstruction")
    selected = sorted([im for im in model.images.values() if im.has_pose and im.name.startswith(camera_name + "/")], key=lambda im: im.name)
    xyz, rgb, report = [], [], []
    cv2.setNumThreads(1)
    for a, b in zip(selected[:-1:2], selected[1::2]):
        if int(Path(b.name).stem) - int(Path(a.name).stem) > 2:
            continue
        if a.camera_id != b.camera_id:
            raise ValueError("temporal stereo pair must share one fitted camera")
        points, colors, detail = stereo_pair(a, b, model.cameras[a.camera_id], Path(images), scale, masks=masks)
        report.append(detail)
        if len(points):
            xyz.append(points @ rotate.T * scale + offset)
            rgb.append(colors)
    if not xyz:
        raise ValueError("no consistent stereo points")
    xyz, rgb = np.vstack(xyz), np.vstack(rgb)
    near = cKDTree(path).query(xyz)[0] <= 100
    xyz, rgb = xyz[near], rgb[near]
    # Voxel thinning prevents isolated pairs from flooding the visible geometry.
    _, ix = np.unique(np.floor(xyz / 0.15).astype(np.int64), axis=0, return_index=True)
    xyz, rgb = xyz[ix], rgb[ix]
    if len(xyz) < 100:
        raise ValueError("fewer than 100 consistent stereo points survived")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.chmod(0o700)
    (output / "tiles").mkdir(mode=0o700)
    _write_json(output / "drive.json", drive)
    tiles = []
    cells = np.floor(xyz[:, :2] / 48).astype(np.int64)
    unique, assignment = np.unique(cells, axis=0, return_inverse=True)
    for i in range(len(unique)):
        keep = assignment == i
        pts = xyz[keep]
        name = f"stereo-{i:04d}"
        file = f"tiles/{name}.ply"
        _write_ply(output / file, pts, rgb[keep], np.full(len(pts), 0.07))
        tiles.append(dict(id=name, file=file, kind="static", layer="experimental-stereo",
            count=len(pts), bbox=np.r_[pts.min(0), pts.max(0)].tolist(),
            t_min=0, t_max=drive["duration"]))
    _write_json(output / "map.json", dict(kind="sparse-preview", quality=quality_summary(quality),
                                        t_end=drive["duration"], tiles=tiles))
    summary = dict(provenance, quality=quality,
        representation="filtered temporal stereo points from experimental SfM poses",
        stereo_camera=camera_name, points=len(xyz), tiles=len(tiles), stereo_pairs=report,
        explicit_allow_masks=masks is not None,
        limitations=provenance["limitations"] + ["Temporal stereo assumes static surfaces; moving objects and repeated patterns can remain wrong", "No independent geometric accuracy validation"])
    _write_json(output / "provenance.json", summary)
    return dict(points=len(xyz), pairs=len(report), tiles=len(tiles), alignment_residual=residual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--sparse-scene", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--camera", default="left_pillar")
    parser.add_argument("--diagnostic", action="store_true", help="export failed geometry with explicit quality flags")
    parser.add_argument("--masks", help="original-pixel binary allow masks at <root>/<image-name>.png; 255 allows, 0 excludes")
    a = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(run(a.model, a.images, a.sparse_scene, a.out, a.camera, diagnostic=a.diagnostic, masks=a.masks)))
