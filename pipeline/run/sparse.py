"""CPU-only experimental SfM preview from an already ingested six-camera drive.

This estimates image cameras from feature tracks, without a stored vehicle rig.
It produces measured sparse points, not production geometry or a certified rig.
All images, databases and reconstructed parameters go to an explicit external
workspace. Run with --help for the standalone entry point.
"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pycolmap


CAMS = ("front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater")


def outside_checkout(path):
    path = Path(path).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]
    if path == checkout or checkout in path.parents:
        raise ValueError("SfM images and scene outputs must be outside the code checkout")
    return path


def prepare(drive, work, bounds, hz, width):
    images = work / "images"
    image_times = {}
    samples = []
    for cam in CAMS:
        rows = json.loads((drive / "cams" / f"{cam}.json").read_text())
        times = np.array([r["t"] for r in rows])
        used = set()
        for k, target in enumerate(np.arange(bounds[0], bounds[1] + 1e-6, 1 / hz)):
            i = int(np.argmin(abs(times - target)))
            if abs(times[i] - target) > 0.06 or i in used:
                continue
            used.add(i)
            row = rows[i]
            name = f"{cam}/{k:06d}.jpg"
            dest = images / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            im = cv2.imread(str(drive / "frames" / cam / f"{row['n']:06d}.jpg"))
            if im is None:
                raise ValueError(f"missing decoded image for {cam}")
            h, w = im.shape[:2]
            im = cv2.resize(im, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(dest), im, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise IOError(dest)
            image_times[name] = float(row["t"])
            samples.append(dict(name=name, camera=cam, t=float(row["t"]), native_frame=row["n"]))
    if any(sum(r["camera"] == cam for r in samples) < 8 for cam in CAMS):
        raise ValueError("need at least eight synchronized selected images per camera")
    (work / "samples.json").write_text(json.dumps(samples, indent=2))
    return images, image_times


def reconstruct(drive, work, bounds, hz=1, width=1000, threads=6, max_seconds=900):
    work = outside_checkout(work)
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use an empty SfM work directory; existing artifacts will not be overwritten")
    cv2.setNumThreads(1)
    images, image_times = prepare(Path(drive), work, bounds, hz, width)
    db = work / "database.db"
    ext = pycolmap.FeatureExtractionOptions()
    ext.num_threads = threads
    ext.use_gpu = False
    ext.sift.max_num_features = 3500
    ext.sift.peak_threshold = 0.004
    # Generic lens-type initial guesses, not Model 3 calibration. Bundle adjustment
    # fits focal length and distortion from these images. The wide rear lens needs
    # a fisheye model; front/side image models can be refined independently.
    for cam in CAMS:
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "RADIAL_FISHEYE" if cam == "back" else "SIMPLE_RADIAL"
        reader.default_focal_length_factor = 0.45 if cam == "back" else 1.2
        pycolmap.extract_features(db, images,
            image_names=[n for n in image_times if n.startswith(cam + "/")],
            camera_mode=pycolmap.CameraMode.PER_FOLDER,
            reader_options=reader, extraction_options=ext, device=pycolmap.Device.cpu)
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = threads
    matching.use_gpu = False
    matching.guided_matching = True
    pycolmap.match_exhaustive(db, matching_options=matching, device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = threads
    options.random_seed = 42
    options.max_num_models = 6
    options.min_model_size = 8
    options.max_runtime_seconds = max_seconds
    options.mapper.init_min_tri_angle = 8
    options.mapper.init_min_num_inliers = 60
    options.ba_local_max_num_iterations = 30
    options.ba_global_max_num_iterations = 60
    out = work / "models"
    out.mkdir()
    models = pycolmap.incremental_mapping(db, images, out, options=options)
    if not models:
        raise ValueError("SfM did not reconstruct any connected scene")
    # Prefer the largest coherent model; disconnected models are never overlaid.
    index, model = max(models.items(), key=lambda r: r[1].num_reg_images())
    counts = {cam: 0 for cam in CAMS}
    for im in model.images.values():
        if im.has_pose:
            counts[im.name.split('/')[0]] += 1
    report = dict(kind="experimental-sparse-sfm", selected_model=index,
        selected_images=len(image_times), registered_images=model.num_reg_images(),
        registered_cameras=counts, points3D=model.num_points3D(),
        mean_reprojection_error_px=model.compute_mean_reprojection_error(),
        components=len(models), all_six_connected=all(counts.values()),
        calibration="image-based intrinsics and poses; vehicle rig not validated",
        production_geometry=False, window=bounds)
    (work / "reconstruction-report.json").write_text(json.dumps(report, indent=2))
    return model, image_times, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path, help="ingested data/drive directory")
    parser.add_argument("--work", required=True, type=Path, help="fresh private external work directory")
    parser.add_argument("--scene", required=True, type=Path, help="private external scene output")
    parser.add_argument("--window", required=True, type=float, nargs=2)
    parser.add_argument("--hz", type=float, default=1)
    parser.add_argument("--width", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument("--diagnostic", action="store_true", help="retain explicitly flagged geometry after failed quality checks")
    args = parser.parse_args()
    if (not all(math.isfinite(v) for v in [*args.window, args.hz])
            or args.window[0] >= args.window[1] or args.hz <= 0
            or args.width < 320 or args.threads < 1 or args.max_seconds < 1):
        parser.error("invalid time window, sampling rate, width, thread count or runtime")
    os.umask(0o077)
    drive = args.drive.expanduser()
    work = outside_checkout(args.work)
    scene = outside_checkout(args.scene)
    if scene.exists() and any(scene.iterdir()):
        parser.error("use an empty scene output directory; existing artifacts will not be overwritten")
    model, times, report = reconstruct(drive, work, args.window,
        args.hz, args.width, args.threads, args.max_seconds)
    if __package__:
        from .sparse_export import export_scene
    else:
        from sparse_export import export_scene
    report["export"] = export_scene(model, drive, times, scene, diagnostic=args.diagnostic)
    (work / "reconstruction-report.json").write_text(json.dumps(report, indent=2))
    # Detailed report is local: do not print coordinates, camera parameters or photos.
    print("Sparse preview exported. Detailed reconstruction report remains in the private workspace.")


if __name__ == "__main__":
    main()
