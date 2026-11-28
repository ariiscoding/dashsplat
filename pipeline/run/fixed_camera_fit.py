"""Bounded appearance fitting of measured, immutable geometry with MetalSplat.

Inputs and outputs are private and outside the checkout. This adapter imports
no vehicle rig or scene globals. It never moves/adds/removes Gaussian centres,
rotates their axes, or changes their normal thickness. Full allowed-static RGB
error includes pixels where the renderer has no geometry. An improving score
does not establish correct geometry, calibration, or useful novel views.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

try:
    from .fitting_contract import (camera_intrinsics, image_metrics, load_view,
                                   read_manifest, validate_seeds)
except ImportError:
    from fitting_contract import (camera_intrinsics, image_metrics, load_view,
                                  read_manifest, validate_seeds)


PINNED_METALSPLAT = "84e8c3a433f71c107e9387d3f72a765436c11f6e"
CHECKOUT = Path(__file__).resolve().parents[2]


def private_path(path):
    path = Path(path).expanduser().resolve()
    if path == CHECKOUT or CHECKOUT in path.parents:
        raise ValueError("fitting inputs/outputs must be outside the source checkout")
    return path


def source_checkout(path):
    path = private_path(path)
    if not (path / "src/metalsplat/__init__.py").is_file():
        raise ValueError("provide a local MetalSplat source checkout")
    commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    if commit != PINNED_METALSPLAT:
        raise ValueError("MetalSplat must be at the reviewed pinned commit")
    dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                           check=True, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise ValueError("MetalSplat tracked source differs from the reviewed commit")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(manifest_path, max_splats=250_000):
    manifest_path = private_path(manifest_path)
    manifest = read_manifest(manifest_path)
    with np.load(manifest["seeds"], allow_pickle=False) as data:
        seeds = validate_seeds(dict(data))
    if len(seeds["means"]) > max_splats:
        raise ValueError("seed count exceeds the explicit splat budget")
    views = []
    for view in manifest["views"]:
        target, allow = load_view(view)
        if target.shape[0] * target.shape[1] > 2_000_000:
            raise ValueError("view exceeds the bounded two-megapixel fitting budget")
        views.append(dict(view, target=target, allow=allow))
    return manifest, seeds, views


def bounded_packet(torch, base, raw, scale_ratio, color_delta, opacity_delta):
    """Zero raw parameters reproduce seeds; only tangent footprint/RGB/alpha vary."""
    tangent = base["scales"][:, :2] * torch.exp(math.log(scale_ratio) * raw["tangent"].tanh())
    scales = torch.cat((tangent, base["scales"][:, 2:]), dim=1)
    colors = (base["colors"] + color_delta * raw["color"].tanh()).clamp(0., 1.)
    opacities = (base["opacities"] + opacity_delta * raw["opacity"].tanh()).clamp(.05, .98)
    return SimpleNamespace(means=base["means"], scales=scales, quats=base["quats"],
                           opacities=opacities, colors=colors, sh_degree=0)


def full_static_loss(torch, image, target, allow):
    """Never intersect the fixed semantic allow mask with rendered coverage."""
    return ((image - target).abs() * allow[..., None]).sum() / (allow.sum() * 3)


def write_ply(path, params):
    names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1",
             "rot_2", "rot_3", "opacity", "f_dc_0", "f_dc_1", "f_dc_2"]
    rows = np.empty((len(params["means"]), len(names)), dtype="<f4")
    rows[:, :3] = params["means"]
    rows[:, 3:6] = np.log(params["scales"])
    rows[:, 6:10] = params["quats"]
    alpha = params["opacities"]
    rows[:, 10] = np.log(alpha / (1 - alpha))
    rows[:, 11:14] = (params["colors"] - .5) / .28209479177387814
    header = "ply\nformat binary_little_endian 1.0\n"
    header += f"element vertex {len(rows)}\n"
    header += "".join(f"property float {name}\n" for name in names) + "end_header\n"
    with Path(path).open("xb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(rows.tobytes())
    Path(path).chmod(0o600)


def save_json(path, data):
    with Path(path).open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    Path(path).chmod(0o600)


def aggregate_metrics(metrics):
    """Pool static pixels across views; never average PSNR or coverage-selected RGB."""
    result = {}
    for split in ("train", "holdout"):
        rows = [row for row in metrics if row["split"] == split]
        count = sum(row["allowed_pixels"] for row in rows)
        if count <= 0:
            raise ValueError("each split must have allowed static pixels")
        def average(key):
            return sum(row[key] * row["allowed_pixels"] for row in rows) / count
        mse = sum(row["rmse"] ** 2 * row["allowed_pixels"] for row in rows) / count
        result[split] = dict(views=len(rows), allowed_pixels=count, mae=average("mae"),
                             rmse=math.sqrt(mse), psnr=None if mse == 0 else -10 * math.log10(mse),
                             coverage_fraction=average("coverage_fraction"), mean_alpha=average("mean_alpha"))
    return result


def validate_settings(steps, learning_rate, scale_ratio, color_delta, opacity_delta):
    if not isinstance(steps, int) or not 1 <= steps <= 1000:
        raise ValueError("steps must be an integer between 1 and 1000")
    values = (learning_rate, scale_ratio, color_delta, opacity_delta)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("fitting settings must be finite")
    if not 0 < learning_rate <= .1:
        raise ValueError("learning rate must lie in (0,.1]")
    if not 1 <= scale_ratio <= 1.25 or not 0 <= color_delta <= .15 or not 0 <= opacity_delta <= .20:
        raise ValueError("requested fitting bounds exceed the measured-footprint experiment")


def run(manifest_path, source, output, *, steps=100, learning_rate=.03,
        scale_ratio=1.25, color_delta=.15, opacity_delta=.20, allow_mps=False):
    if not allow_mps:
        raise ValueError("MPS fitting requires explicit --allow-mps after input approval and GPU release")
    validate_settings(steps, learning_rate, scale_ratio, color_delta, opacity_delta)
    manifest, seeds, views = prepare(manifest_path)
    source = source_checkout(source)
    output = private_path(output)
    if output.exists():
        raise FileExistsError("choose a fresh private output directory")
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    sys.path.insert(0, str(source / "src"))
    import torch
    import metalsplat
    from metalsplat import Camera, render
    if Path(metalsplat.__file__).resolve().parent != source / "src/metalsplat":
        raise ValueError("another MetalSplat package was already imported")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")

    def gpu(value):
        return torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device="mps")

    base = {key: gpu(value) for key, value in seeds.items()}
    n = len(seeds["means"])
    raw = {"tangent": torch.zeros((n, 2), device="mps", requires_grad=True),
           "color": torch.zeros((n, 3), device="mps", requires_grad=True),
           "opacity": torch.zeros(n, device="mps", requires_grad=True)}
    optimizer = torch.optim.Adam(list(raw.values()), lr=learning_rate, foreach=False)
    background_rgb = [.0862745098, .1019607843, .1176470588]
    background = gpu(background_rgb)
    cameras = {}
    for view in views:
        K = camera_intrinsics(view["K"], view["pixel_center"])
        T = view["world_from_camera"]
        R = T[:3, :3].T
        t = -R @ T[:3, 3]
        height, width = view["target"].shape[:2]
        cameras[view["id"]] = Camera(gpu(R), gpu(t), K[0, 0], K[1, 1], K[0, 2], K[1, 2], width, height)

    def packet():
        return bounded_packet(torch, base, raw, scale_ratio, color_delta, opacity_delta)

    def draw(model, view):
        return render(model, cameras[view["id"]], near=.25, eps2d=.18,
                      antialias=False, background=background, return_aux=True)

    def evaluate(label):
        directory = output / label
        directory.mkdir(mode=0o700)
        metrics = []
        with torch.no_grad():
            model = packet()
            for index, view in enumerate(views):
                aux = draw(model, view)
                rgb = aux.image.cpu().numpy()
                alpha = 1 - aux.final_T.cpu().numpy()
                score = image_metrics(rgb, view["target"], view["allow"], alpha)
                # Numeric filenames prevent view identifiers becoming paths.
                filename = f"view-{index:03d}.png"
                Image.fromarray(np.uint8(np.rint(np.clip(rgb, 0, 1) * 255))).save(directory / filename)
                (directory / filename).chmod(0o600)
                metrics.append(dict(id=view["id"], source_id=view["source_id"], split=view["split"],
                                    rendered_image=f"{label}/{filename}", **score))
        return metrics

    input_identity = dict(manifest_sha256=sha256(manifest_path), seeds_sha256=sha256(manifest["seeds"]),
                          views=[dict(id=v["id"], source_id=v["source_id"], split=v["split"],
                                      image_sha256=sha256(v["image"]), mask_sha256=sha256(v["mask"])) for v in views])
    save_json(output / "inputs.json", input_identity)
    write_ply(output / "before.ply", seeds)
    before = evaluate("before")
    save_json(output / "before-metrics.json", before)
    train = [view for view in views if view["split"] == "train"]
    history = []
    started = time.monotonic()
    for step in range(steps):
        view = train[step % len(train)]
        optimizer.zero_grad(set_to_none=True)
        aux = draw(packet(), view)
        photometric = full_static_loss(torch, aux.image, gpu(view["target"]), gpu(view["allow"]))
        prior = sum(value.tanh().square().mean() for value in raw.values()) * .001
        loss = photometric + prior
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError("nonfinite fitting loss; no fitted output was accepted")
        loss.backward()
        for name, value in raw.items():
            if value.grad is None or not bool(torch.isfinite(value.grad).all().item()):
                raise RuntimeError(f"missing/nonfinite {name} gradient")
        optimizer.step()
        if step == 0 or (step + 1) % 10 == 0 or step == steps - 1:
            item = dict(step=step + 1, photometric_l1=float(photometric.detach().item()),
                        prior=float(prior.detach().item()), elapsed_seconds=time.monotonic() - started)
            history.append(item)
            print(json.dumps(dict(progress=item), allow_nan=False), flush=True)
    torch.mps.synchronize()
    training_seconds = time.monotonic() - started
    with torch.no_grad():
        fitted = {key: getattr(packet(), key).cpu().numpy() for key in seeds}
    fitted = validate_seeds(fitted)
    if (not np.array_equal(fitted["means"], seeds["means"])
            or not np.array_equal(fitted["quats"], seeds["quats"])
            or not np.array_equal(fitted["scales"][:, 2], seeds["scales"][:, 2])):
        raise RuntimeError("immutable geometry changed")
    after = evaluate("after")
    np.savez_compressed(output / "fitted.npz", **fitted)
    (output / "fitted.npz").chmod(0o600)
    write_ply(output / "after.ply", fitted)
    report = dict(status="experimental appearance fit; geometry and novel-view quality unvalidated",
                  metalsplat_commit=PINNED_METALSPLAT, torch_version=torch.__version__,
                  gaussian_count=n, steps=steps, training_seconds=training_seconds,
                  settings=dict(learning_rate=learning_rate, scale_ratio=scale_ratio, color_delta=color_delta,
                                opacity_delta=opacity_delta, background_rgb=background_rgb, antialias=False,
                                near=.25, eps2d=.18, prior_weight=.001),
                  immutable=["means", "quats", "normal_thickness", "camera_poses", "intrinsics", "allow_masks"],
                  loss="mean absolute RGB over every allowed static pixel, including uncovered background",
                  geometry_source_ids=manifest["geometry_source_ids"], before=before, after=after,
                  aggregate_before=aggregate_metrics(before), aggregate_after=aggregate_metrics(after), history=history)
    save_json(output / "report.json", report)
    return report


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="private pinned MetalSplat checkout")
    parser.add_argument("--output", type=Path, help="fresh private output directory")
    parser.add_argument("--validate-only", action="store_true", help="CPU validation; no output files or MPS calls")
    parser.add_argument("--allow-mps", action="store_true", help="explicit GPU release and concrete-input approval")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=.03)
    args = parser.parse_args()
    if args.validate_only:
        _, seeds, views = prepare(args.manifest)
        print(json.dumps(dict(validated=True, gaussians=len(seeds["means"]),
                              train_views=sum(v["split"] == "train" for v in views),
                              holdout_views=sum(v["split"] == "holdout" for v in views),
                              allowed_static_pixels=[int(v["allow"].sum()) for v in views])))
        return
    if args.source is None or args.output is None or not args.allow_mps:
        parser.error("fitting requires --source, --output, and --allow-mps")
    report = run(args.manifest, args.source, args.output, steps=args.steps,
                 learning_rate=args.learning_rate, allow_mps=True)
    print(json.dumps(dict(completed=True, steps=report["steps"], training_seconds=report["training_seconds"])))


if __name__ == "__main__":
    main()
