"""Conservative rejection checks for experimental camera reconstructions.

A low reprojection error is not a validation result. These checks detect some
gross inconsistencies; passing them still returns ``unvalidated``. Thresholds
are generic diagnostic bounds, not measurements or calibration for any vehicle.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


THRESHOLDS = dict(min_frames=8, max_sync_error_s=0.08,
    rigid_rotation_p95_deg=5.0, rigid_translation_baseline_fraction=0.5,
    rigid_translation_step_fraction=0.25, camera_scale_ratio=1.35,
    trajectory_shape_p95_span_fraction=0.08,
    trajectory_vertical_span_fraction=0.15, min_travel_m=5.0)


def _fit_shape(source, target):
    a = source - source.mean(0)
    b = target - target.mean(0)
    variance = np.mean(np.sum(a * a, axis=1))
    if variance <= 1e-12:
        return None
    u, values, vh = np.linalg.svd(b.T @ a / len(a))
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u @ vh)
    r = (u * signs) @ vh
    scale = (values * signs).sum() / variance
    residual = np.linalg.norm(scale * a @ r.T - b, axis=1)
    span = np.linalg.norm(np.ptp(target, axis=0))
    return float(np.percentile(residual, 95) / max(span, 1e-12))


def audit_reconstruction(reconstruction, image_times, timeline=None):
    """Return local diagnostic evidence; never return a validated/pass status."""
    thresholds = dict(THRESHOLDS)
    reasons, cameras, rigid = [], {}, {}
    groups = {}
    for image in reconstruction.images.values():
        if image.has_pose and image.name in image_times:
            groups.setdefault(Path(image.name).parts[0], []).append(image)
    for images in groups.values():
        images.sort(key=lambda im: image_times[im.name])
    telemetry = None
    if timeline is not None:
        if isinstance(timeline, (str, Path)):
            with np.load(timeline) as data:
                telemetry = {k: data[k] for k in ("t", "speed", "x", "y") if k in data}
        else:
            telemetry = timeline
    scales = {}
    for name, images in groups.items():
        record = cameras[name] = dict(frames=len(images), sufficient=False)
        if len(images) < thresholds["min_frames"]:
            continue
        t = np.array([image_times[im.name] for im in images], dtype=float)
        centers = np.array([im.projection_center() for im in images])
        if not np.isfinite(centers).all() or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            reasons.append(f"{name}: camera positions or timestamps are invalid")
            continue
        record["sufficient"] = True
        steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        record["step_max_over_median"] = float(steps.max() / max(np.median(steps), 1e-12))
        up = np.median([-im.cam_from_world().rotation.matrix()[1] for im in images], axis=0)
        up /= max(np.linalg.norm(up), 1e-12)
        height = centers @ up
        horizontal = centers - height[:, None] * up
        vertical = float(np.ptp(height) / max(np.linalg.norm(np.ptp(horizontal, axis=0)), 1e-12))
        record["vertical_span_over_horizontal"] = vertical
        if telemetry is not None and t[0] >= telemetry["t"][0] - .1 and t[-1] <= telemetry["t"][-1] + .1:
            tt = telemetry["t"]
            speed = np.maximum(telemetry["speed"], 0)
            odo = np.r_[0, np.cumsum(np.diff(tt) * (speed[:-1] + speed[1:]) * .5)]
            travel = float(np.interp(t[-1], tt, odo) - np.interp(t[0], tt, odo))
            if travel >= thresholds["min_travel_m"] and steps.sum() > 1e-10:
                scales[name] = travel / steps.sum()
                shape = None
                if "x" in telemetry and "y" in telemetry:
                    target = np.column_stack([np.interp(t, tt, telemetry["x"]),
                        np.interp(t, tt, telemetry["y"]), np.zeros(len(t))])
                    shape = _fit_shape(centers, target)
                record["telemetry_shape_p95_span_fraction"] = shape
                if shape is not None and shape > thresholds["trajectory_shape_p95_span_fraction"] and vertical > thresholds["trajectory_vertical_span_fraction"]:
                    reasons.append(f"{name}: trajectory shape and height disagree with road-motion telemetry")
    names = sorted(groups)
    for i, first in enumerate(names):
        refs = {Path(im.name).name: im for im in groups[first]}
        for second in names[i + 1:]:
            pairs = [(refs[Path(im.name).name], im) for im in groups[second]
                if Path(im.name).name in refs and abs(image_times[im.name] - image_times[refs[Path(im.name).name].name]) <= thresholds["max_sync_error_s"]]
            if len(pairs) < thresholds["min_frames"]:
                continue
            rotations, translations, centers = [], [], []
            for a, b in pairs:
                ra, rb = a.cam_from_world().rotation.matrix(), b.cam_from_world().rotation.matrix()
                rotations.append(rb @ ra.T)
                translations.append(rb @ (a.projection_center() - b.projection_center()))
                centers.append(a.projection_center())
            rotations = Rotation.from_matrix(np.array(rotations))
            angles = np.rad2deg((rotations * rotations.mean().inv()).magnitude())
            translations = np.array(translations)
            median = np.median(translations, axis=0)
            scatter = float(np.percentile(np.linalg.norm(translations - median, axis=1), 95))
            step = float(np.median(np.linalg.norm(np.diff(centers, axis=0), axis=1)))
            baseline = float(np.linalg.norm(median))
            rp95 = float(np.percentile(angles, 95))
            bp95 = scatter / max(baseline, step * .05, 1e-12)
            sp95 = scatter / max(step, 1e-12)
            rigid[f"{first}/{second}"] = dict(synchronized_frames=len(pairs),
                rotation_p95_deg=rp95, translation_p95_baseline_fraction=bp95,
                translation_p95_step_fraction=sp95)
            if rp95 > thresholds["rigid_rotation_p95_deg"]:
                reasons.append(f"{first} / {second}: recovered relative camera orientation is not rigid")
            if bp95 > thresholds["rigid_translation_baseline_fraction"] and sp95 > thresholds["rigid_translation_step_fraction"]:
                reasons.append(f"{first} / {second}: recovered relative camera position is not rigid")
    scale_ratio = max(scales.values()) / min(scales.values()) if len(scales) >= 2 else None
    if scale_ratio is not None and scale_ratio > thresholds["camera_scale_ratio"]:
        reasons.append("Registered camera paths require inconsistent scales against the same speed telemetry")
    return dict(status="failed" if reasons else "unvalidated", reasons=reasons,
        thresholds=thresholds, cameras=cameras, rigid_pairs=rigid,
        camera_scale_ratio=scale_ratio,
        limitations=["These checks can reject gross failures but cannot validate geometry",
                     "Missing or sparse cameras remain unvalidated",
                     "No held-out calibration, body masks, or rolling-shutter validation"])


def quality_summary(report):
    return dict(status=report["status"], reasons=report["reasons"])
