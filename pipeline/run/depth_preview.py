"""Fuse locally predicted multiview depth into an estimated-surface viewer preview.

Input NPZ: images (N,H,W,3 uint8 RGB), depth/confidence/mask (N,H,W),
intrinsics (N,3,3), world_from_camera (N,4,4, OpenCV axes), timestamps (N).
Depth is positive camera-z depth, not radial distance along a unit camera ray.
Pixel centres use OpenCV integer coordinates. Model output is an estimate, not
vehicle calibration. Cross-view checks reject disagreement; they cannot prove
correctness when a model makes the same mistake in several views.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def validate(data):
    depth = np.asarray(data["depth"], dtype=np.float32)
    if depth.ndim != 3 or len(depth) < 3 or min(depth.shape[1:]) < 8:
        raise ValueError("need at least three depth maps of at least 8 x 8 pixels")
    n, h, w = depth.shape
    images = np.asarray(data["images"])
    K = np.asarray(data["intrinsics"], dtype=np.float64)
    T = np.asarray(data["world_from_camera"], dtype=np.float64)
    times = np.asarray(data["timestamps"], dtype=np.float64)
    mask = np.asarray(data["mask"], dtype=bool)
    confidence = np.asarray(data["confidence"], dtype=np.float32)
    if images.shape != (n, h, w, 3) or images.dtype != np.uint8:
        raise ValueError("images must be uint8 RGB on the depth pixel grid")
    if K.shape != (n, 3, 3) or T.shape != (n, 4, 4):
        raise ValueError("intrinsics or camera poses have incorrect shape")
    if times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if mask.shape != depth.shape or confidence.shape != depth.shape:
        raise ValueError("mask and confidence must share the depth grid")
    if not np.isfinite(K).all() or np.any(K[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("invalid focal length or non-finite intrinsics")
    if (not np.allclose(K[:, 2], [0, 0, 1]) or not np.allclose(K[:, 0, 1], 0)
            or not np.allclose(K[:, 1, 0], 0)):
        raise ValueError("only zero-skew pinhole intrinsics are supported")
    R = T[:, :3, :3]
    if (not np.isfinite(T).all() or not np.allclose(T[:, 3], [0, 0, 0, 1])
            or not np.allclose(R.transpose(0, 2, 1) @ R, np.eye(3), atol=2e-4)
            or not np.allclose(np.linalg.det(R), 1, atol=2e-4)):
        raise ValueError("camera poses must be finite rigid camera-to-world transforms")
    if np.linalg.norm(np.ptp(T[:, :3, 3], axis=0)) < 1e-4:
        raise ValueError("camera poses have no translation baseline")
    mask &= np.isfinite(depth) & (depth > 0) & np.isfinite(confidence)
    return images, depth, confidence, mask, K, T, times


def unproject(depth, K, T):
    v, u = np.indices(depth.shape, dtype=np.float32)
    xyz = np.stack(((u - K[0, 2]) / K[0, 0] * depth,
                    (v - K[1, 2]) / K[1, 1] * depth, depth), -1)
    return xyz @ T[:3, :3].T + T[:3, 3]


def cross_view_support(index, xyz, depths, masks, Ks, poses, relative_tolerance=0.04,
                       absolute_tolerance=0.15, neighbors=6, min_parallax_deg=0.25):
    """Count other views that agree in depth and round-trip reprojection.

    Views with no camera baseline or negligible ray parallax never count as
    independent support. A farther
    surface behind an occluder does not count as agreement. No interpolation is
    used across depth discontinuities.
    """
    h, w = depths.shape[1:]
    count = np.zeros(len(xyz), np.uint16)
    errors = np.zeros(len(xyz), np.float64)
    order = sorted((j for j in range(len(poses)) if j != index), key=lambda j: abs(j - index))
    for j in order[:neighbors]:
        if np.linalg.norm(poses[j, :3, 3] - poses[index, :3, 3]) < 1e-4:
            continue
        p = (xyz - poses[j, :3, 3]) @ poses[j, :3, :3]
        z = p[:, 2]
        uv = p[:, :2] / np.maximum(z[:, None], 1e-8)
        uv = uv * [Ks[j, 0, 0], Ks[j, 1, 1]] + Ks[j, :2, 2]
        inside = (z > 0) & np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        ids = np.flatnonzero(inside)
        source_rays = xyz[ids] - poses[index, :3, 3]
        target_rays = xyz[ids] - poses[j, :3, 3]
        # Baseline in arbitrary model units alone cannot establish independent
        # geometric evidence. Require a minimum angle between the viewing rays.
        parallax = np.arctan2(np.linalg.norm(np.cross(source_rays, target_rays), axis=1),
                             np.einsum("ni,ni->n", source_rays, target_rays))
        ids = ids[parallax >= np.deg2rad(min_parallax_deg)]
        ij = np.rint(uv[ids]).astype(int)
        good = masks[j, ij[:, 1], ij[:, 0]]
        ids, ij = ids[good], ij[good]
        dz = depths[j, ij[:, 1], ij[:, 0]]
        residual = np.abs(dz - z[ids])
        good = residual <= np.maximum(absolute_tolerance, relative_tolerance * z[ids])
        ids, ij, dz, residual = ids[good], ij[good], dz[good], residual[good]
        q = np.c_[(ij[:, 0] - Ks[j, 0, 2]) / Ks[j, 0, 0] * dz,
                  (ij[:, 1] - Ks[j, 1, 2]) / Ks[j, 1, 1] * dz, dz]
        q = q @ poses[j, :3, :3].T + poses[j, :3, 3]
        source = (q - poses[index, :3, 3]) @ poses[index, :3, :3]
        original = (xyz[ids] - poses[index, :3, 3]) @ poses[index, :3, :3]
        uv_back = source[:, :2] / np.maximum(source[:, 2:], 1e-8)
        uv_original = original[:, :2] / np.maximum(original[:, 2:], 1e-8)
        cycle = np.linalg.norm((uv_back - uv_original) * [Ks[index, 0, 0], Ks[index, 1, 1]], axis=1)
        agree = (source[:, 2] > 0) & (cycle <= 2.0)
        count[ids[agree]] += 1
        errors[ids[agree]] += residual[agree] / z[ids[agree]]
    return count, errors / np.maximum(count, 1)


def display_frame(poses):
    centers = poses[:, :3, 3]
    up = -np.median(poses[:, :3, 1], axis=0)
    length = np.linalg.norm(up)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("camera up directions cancel; no usable display orientation")
    up /= length
    forward = centers[-1] - centers[0]
    forward -= up * (forward @ up)
    if np.linalg.norm(forward) < 1e-6:
        raise ValueError("camera path has no usable horizontal baseline")
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    return np.asarray([forward, left, up]), centers[0]


def path_yaw(path, timestamps):
    """Display travel heading from camera centres, independent of lens direction.

    Hold the last incoming horizontal segment heading through stops; use the
    first travel direction for any leading stationary samples. Ignore speeds
    below 1% of the larger of the 90th-percentile segment speed and the path
    excursion divided by duration. This scale-invariant display heuristic
    suppresses small pose jitter; it is not a calibrated vehicle stop detector
    or an estimate of vehicle facing direction (in particular when reversing).
    """
    path = np.asarray(path, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 2
            or timestamps.shape != (len(path),) or not np.isfinite(path).all()
            or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0)):
        raise ValueError("path heading requires finite camera centres and increasing timestamps")
    delta = np.diff(path[:, :2], axis=0)
    distances = np.linalg.norm(delta, axis=1)
    speeds = distances / np.diff(timestamps)
    excursion = np.linalg.norm(np.ptp(path[:, :2], axis=0))
    reference_speed = max(np.percentile(speeds, 90), excursion / (timestamps[-1] - timestamps[0]))
    # Relative numerical precision only: model units have no verified metric scale.
    numerical_floor = np.finfo(float).eps * np.max(np.abs(path[:, :2])) * 32
    moving = (speeds > reference_speed * 0.01) & (distances > numerical_floor)
    if not moving.any():
        raise ValueError("camera path has no meaningful horizontal movement for heading")
    segment_yaw = np.arctan2(delta[:, 1], delta[:, 0])
    last = segment_yaw[np.flatnonzero(moving)[0]]
    yaw = np.empty(len(path))
    yaw[0] = last
    for i, is_moving in enumerate(moving):
        if is_moving:
            last = segment_yaw[i]
        yaw[i + 1] = last
    return np.unwrap(yaw)


def write_surfaces(path, xyz, colors, scales, rotations):
    names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1",
             "rot_2", "rot_3", "opacity", "f_dc_0", "f_dc_1", "f_dc_2"]
    rows = np.zeros((len(xyz), len(names)), dtype="<f4")
    rows[:, :3] = xyz
    rows[:, 3:6] = np.log(scales)
    quat = Rotation.from_matrix(rotations).as_quat()  # xyzw -> PLY wxyz
    rows[:, 6:10] = quat[:, [3, 0, 1, 2]]
    rows[:, 10] = np.log(0.85 / 0.15)
    rows[:, 11:14] = (colors / 255.0 - 0.5) / 0.28209479177387814
    header = "ply\nformat binary_little_endian 1.0\n"
    header += f"element vertex {len(rows)}\n"
    header += "".join(f"property float {name}\n" for name in names) + "end_header\n"
    with path.open("wb") as out:
        out.write(header.encode("ascii"))
        out.write(rows.tobytes())
    path.chmod(0o600)


def resampled_scales(scales, cell_counts, voxel):
    """Match the tangent display kernel to the spacing after cell decimation.

    A retained sample represents an occupied sampling cell, not only its original
    pixel patch. A half-cell tangent sigma makes adjacent decimated samples overlap
    without moving their centres or thickening the surface normal. Never enlarge
    a singleton cell, and never shrink a larger original footprint. This changes
    display coverage only: no sample centres, depth estimates or occupied-cell
    entries are added. Gaussian tails are not clipped to the cell boundary.
    """
    result = np.array(scales, copy=True)
    coarsened = np.asarray(cell_counts) > 1
    result[coarsened, :2] = np.maximum(result[coarsened, :2], voxel * 0.5)
    return result


def run(prediction, output, stride=2, min_support=2, zmax=70, voxel=0.06):
    output = Path(output).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if output == checkout or checkout in output.parents:
        raise ValueError("scene output must be outside the source checkout")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("scene output must be new or empty")
    if stride < 1 or min_support < 1 or zmax <= 0 or voxel <= 0:
        raise ValueError("stride, support, depth limit and voxel size must be positive")
    with np.load(prediction, allow_pickle=False) as data:
        images, depths, confidences, masks, Ks, poses, times = validate(data)
    masks &= depths < zmax
    # Remove occlusion/depth discontinuities before forming surface tangents.
    for i, d in enumerate(depths):
        local_min = cv2.erode(d, np.ones((3, 3), np.uint8))
        local_max = cv2.dilate(d, np.ones((3, 3), np.uint8))
        masks[i] &= (local_max - local_min) < np.maximum(0.2, d * 0.06)
        masks[i, [0, -1], :] = False
        masks[i, :, [0, -1]] = False
    rotation, origin = display_frame(poses)
    groups, reports = [], []
    for i, d in enumerate(depths):
        grid = unproject(d, Ks[i], poses[i])
        sample = np.zeros(d.shape, bool)
        sample[1:-1:stride, 1:-1:stride] = True
        v, u = np.nonzero(masks[i] & sample)
        xyz = grid[v, u]
        support, error = cross_view_support(i, xyz, depths, masks, Ks, poses)
        keep = support >= min_support
        reports.append(dict(frame=i, candidates=len(xyz), supported=int(keep.sum()),
                            median_relative_agreement=float(np.median(error[keep])) if keep.any() else None))
        v, u, xyz = v[keep], u[keep], xyz[keep]
        dx = (grid[v, u + 1] - grid[v, u - 1]) * 0.5
        dy = (grid[v + 1, u] - grid[v - 1, u]) * 0.5
        normal = np.cross(dx, dy)
        norm = np.linalg.norm(normal, axis=1)
        good = norm > 1e-10
        v, u, xyz, dx, dy, normal, norm = [a[good] for a in (v, u, xyz, dx, dy, normal, norm)]
        normal /= norm[:, None]
        tangent = dx / np.maximum(np.linalg.norm(dx, axis=1)[:, None], 1e-10)
        bitangent = np.cross(normal, tangent)
        bases = np.stack((tangent, bitangent, normal), axis=-1)
        scales = np.stack((np.linalg.norm(dx, axis=1), np.linalg.norm(dy, axis=1)), -1) * stride * 0.65
        scales = np.clip(scales, 0.006, 0.35)
        scales = np.c_[scales, np.maximum(np.min(scales, axis=1) * 0.1, 0.002)]
        points = (xyz - origin) @ rotation.T
        bases = np.einsum("ij,njk->nik", rotation, bases)
        groups.append((points, images[i, v, u], scales, bases, confidences[i, v, u]))
    if not any(len(x[0]) for x in groups):
        raise ValueError("no points survived multiview consistency checks")
    points, colors, scales, bases, scores = [np.concatenate([x[k] for x in groups]) for k in range(5)]
    # Keep the strongest sample in each cell, never average across surfaces.
    order = np.argsort(-scores, kind="stable")
    _, indices, cell_counts = np.unique(np.floor(points[order] / voxel).astype(np.int64),
                                       axis=0, return_index=True, return_counts=True)
    keep = order[indices]
    points, colors, scales, bases = (a[keep] for a in (points, colors, scales, bases))
    old_tangents = scales[:, :2].copy()
    scales = resampled_scales(scales, cell_counts, voxel)
    widened = np.any(scales[:, :2] > old_tangents, axis=1)
    path = (poses[:, :3, 3] - origin) @ rotation.T
    distance = cKDTree(path).query(points)[0]
    near = distance <= zmax
    points, colors, scales, bases = (a[near] for a in (points, colors, scales, bases))
    if len(points) < 1000:
        raise ValueError("fewer than 1000 supported surface samples near the camera path")
    t = times - times[0]
    yaw = path_yaw(path, t)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.chmod(0o700)
    (output / "tiles").mkdir(mode=0o700)
    velocity = np.gradient(path, t, axis=0)
    drive = dict(fps=float(1 / np.median(np.diff(t))), duration=float(t[-1]), origin=dict(lat=0, lon=0),
                 t=t.tolist(), x=path[:, 0].tolist(), y=path[:, 1].tolist(), z=path[:, 2].tolist(),
                 yaw=yaw.tolist(), speed=np.linalg.norm(velocity, axis=1).tolist())
    quality = dict(status="unvalidated", reasons=["Neural depth and poses require visual review; metric scale and vehicle calibration are unvalidated."])
    tiles = []
    _, cells = np.unique(np.floor(points[:, :2] / 32).astype(np.int64), axis=0, return_inverse=True)
    for cell in range(cells.max() + 1):
        take = cells == cell
        file = f"tiles/surfaces-{cell:04d}.ply"
        write_surfaces(output / file, points[take], colors[take], scales[take], bases[take])
        tiles.append(dict(id=f"surfaces-{cell:04d}", kind="static", layer="depth-surfaces", file=file,
                          count=int(take.sum()), bbox=np.r_[points[take].min(0), points[take].max(0)].tolist(),
                          t_min=0, t_max=float(t[-1])))
    summary = dict(method="multiview depth with cross-view consistency and oriented surface samples",
                   frames=len(times), duration_s=float(t[-1]), points=len(points), tiles=len(tiles),
                   points_within_15_model_units=int((distance[near] < 15).sum()),
                   frame_reports=reports, quality=quality, calibrated_vehicle_rig=False,
                   metric_scale="model prediction; not verified", min_other_views=min_support,
                   min_ray_parallax_deg=0.25,
                   sampling=dict(voxel_model_units=voxel,
                       tangent_sigma_floor_model_units=voxel * 0.5,
                       resampled_points=int(widened[near].sum()),
                       policy="half-cell tangent sigma only where deduplication removed samples; normal thickness and point centres unchanged"),
                   trajectory="estimated input camera path, not a vehicle axle pose",
                   limitations=["Not optimized Gaussian splats", "Correlated neural errors can survive cross-view checks",
                                "Hidden surfaces remain unobserved", "Moving objects may leave residual ghosts",
                                "Surfel footprints represent occupied sampling cells, not newly observed surfaces; Gaussian tails are not cell-clipped"],
                   world_to_display_rotation=rotation.tolist(), world_origin=origin.tolist())
    for name, value in [("drive.json", drive), ("map.json", dict(kind="sparse-preview", quality=quality,
                         t_end=float(t[-1]), tiles=tiles)), ("provenance.json", summary)]:
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        (output / name).chmod(0o600)
    return {k: summary[k] for k in ("method", "frames", "duration_s", "points", "tiles", "quality")}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--zmax", type=float, default=70)
    parser.add_argument("--voxel", type=float, default=0.06)
    args = parser.parse_args()
    print(json.dumps(run(args.prediction, args.out, args.stride, args.min_support, args.zmax, args.voxel)))


if __name__ == "__main__":
    main()
