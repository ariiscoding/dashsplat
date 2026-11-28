"""CPU-only input and evaluation contract for fixed-camera appearance fitting.

Source IDs identify original captures: all crops/virtual views from a capture
must share its ID. The split checks enforce declared provenance, not proof that
a seed producer actually withheld those images. No renderer or GPU is imported.
"""

import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


FORMAT = "dashsplat-fixed-camera-fit-v1"
CHECKOUT = Path(__file__).resolve().parents[2]


def _private_file(value, label):
    try:
        path = Path(value).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError):
        raise ValueError(f"{label} must be an existing private local file") from None
    if path == CHECKOUT or CHECKOUT in path.parents:
        raise ValueError(f"{label} must remain outside the source checkout")
    if not path.is_file():
        raise ValueError(f"{label} must be a file")
    return path


def _asset(root, value, label):
    if (not isinstance(value, str) or not value or "\\" in value
            or re.match(r"^[a-z][a-z0-9+.-]*:", value, re.I)):
        raise ValueError(f"{label} must be a relative local asset path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must stay inside the manifest directory")
    path = _private_file(root / relative, label)
    if root not in path.parents:
        raise ValueError(f"{label} must stay inside the manifest directory, including symlink parents")
    return path


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _finite_array(value, shape, label):
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be a finite numeric array") from None
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite with shape {shape}")
    return array


def _intrinsics(value):
    k = _finite_array(value, (3, 3), "K")
    if (k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1], atol=1e-9, rtol=0)
            or abs(k[0, 1]) > 1e-9 or abs(k[1, 0]) > 1e-9):
        raise ValueError("K must describe a positive-focal, zero-skew pinhole camera")
    return k


def camera_intrinsics(K, pixel_center):
    """Return renderer intrinsics for raster samples at (column+.5,row+.5).

    OpenCV integer-centre intrinsics gain +.5 in both principal coordinates.
    Half-integer (COLMAP-style) intrinsics are already in the renderer frame.
    This does not resize, crop or undistort the supplied image.
    """
    k = _intrinsics(K)
    if pixel_center not in ("opencv_integer", "half_integer"):
        raise ValueError("pixel_center must explicitly be opencv_integer or half_integer")
    if pixel_center == "opencv_integer":
        k[:2, 2] += 0.5
    return k


def _pose(value):
    pose = _finite_array(value, (4, 4), "world_from_camera")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=2e-4, rtol=0)):
        raise ValueError("world_from_camera must be a proper rigid camera-to-world pose")
    return pose


def read_manifest(path):
    """Read version-1 metadata with private contained paths and disjoint splits.

    Returned seeds/image/mask fields are resolved Paths; K and
    world_from_camera are copied float64 arrays. K retains its declared pixel
    convention until camera_intrinsics() is called. Images and NPZ contents are
    not loaded here.
    """
    path = _private_file(path, "manifest")
    try:
        def bad_constant(_):
            raise ValueError("nonfinite JSON constant")
        document = json.loads(path.read_text(), parse_constant=bad_constant)
    except (OSError, UnicodeError, ValueError):
        raise ValueError("manifest must contain finite valid JSON") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ValueError(f"manifest format must be {FORMAT}")
    views = document.get("views")
    if not isinstance(views, list) or not views:
        raise ValueError("manifest needs train and holdout views")
    normalized = []
    ids = set()
    sources = {"train": set(), "holdout": set()}
    image_paths = {"train": set(), "holdout": set()}
    counts = {"train": 0, "holdout": 0}
    for entry in views:
        if not isinstance(entry, dict):
            raise ValueError("each view must be an object")
        view = dict(entry)
        ident = _identifier(view.get("id"), "view id")
        if ident in ids:
            raise ValueError("view IDs must be unique")
        ids.add(ident)
        source = _identifier(view.get("source_id"), "view source_id")
        split = view.get("split")
        if not isinstance(split, str) or split not in sources:
            raise ValueError("view split must explicitly be train or holdout")
        counts[split] += 1
        sources[split].add(source)
        view["K"] = _intrinsics(view.get("K"))
        camera_intrinsics(view["K"], view.get("pixel_center"))
        view["world_from_camera"] = _pose(view.get("world_from_camera"))
        view["image"] = _asset(path.parent, view.get("image"), "view image")
        view["mask"] = _asset(path.parent, view.get("mask"), "view mask")
        image_paths[split].add(view["image"])
        normalized.append(view)
    if min(counts.values()) < 2:
        raise ValueError("need at least two train views and two holdout views")
    if min(len(values) for values in sources.values()) < 2:
        raise ValueError("need at least two distinct source IDs in each train and holdout split")
    if sources["train"] & sources["holdout"]:
        raise ValueError("train and holdout source IDs must be disjoint, including crops")
    if image_paths["train"] & image_paths["holdout"]:
        raise ValueError("train and holdout must not reuse resolved image paths")
    geometry_ids = document.get("geometry_source_ids")
    if not isinstance(geometry_ids, list) or not geometry_ids:
        raise ValueError("geometry_source_ids must declare the nonempty seed-source set")
    geometry_ids = [_identifier(value, "geometry source_id") for value in geometry_ids]
    if len(set(geometry_ids)) != len(geometry_ids):
        raise ValueError("geometry_source_ids must be unique")
    if not set(geometry_ids) <= sources["train"]:
        raise ValueError("geometry_source_ids must be a subset of train source IDs and exclude holdout")
    return dict(document, views=normalized, geometry_source_ids=geometry_ids,
                seeds=_asset(path.parent, document.get("seeds"), "seeds"))


def load_view(view):
    """Load native RGB uint8 and binary L-mode allow mask without conversion.

    Color/grayscale/palette coercion and resized masks are rejected. A positive
    mask is a declaration of static allowed pixels, not semantic validation.
    """
    image_path = _private_file(view.get("image"), "view image")
    mask_path = _private_file(view.get("mask"), "view mask")
    try:
        with Image.open(image_path) as image:
            if image.mode != "RGB":
                raise ValueError("view image must be native RGB uint8")
            rgb = np.array(image)
        with Image.open(mask_path) as mask_image:
            if mask_image.mode != "L":
                raise ValueError("allow mask must be single-channel uint8 L mode")
            mask = np.array(mask_image)
    except OSError:
        raise ValueError("view image or mask could not be decoded") from None
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0:
        raise ValueError("view image must be nonempty RGB uint8")
    if mask.dtype != np.uint8 or mask.shape != rgb.shape[:2]:
        raise ValueError("allow mask must match the native image dimensions")
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError("allow mask must contain only 0 and 255")
    allow = mask == 255
    if not allow.any():
        raise ValueError("view must contain at least one allowed static pixel")
    return rgb.astype(np.float32) / 255.0, allow


def validate_seeds(data):
    """Validate an already-loaded mapping; caller must use allow_pickle=False.

    Scales are positive linear standard deviations, quaternions are unit wxyz,
    and colors/opacities are physical RGB/alpha rather than SH/logit values.
    Returned float32 copies cannot mutate the original measured seed arrays.
    Alpha endpoint roundoff within 1e-7 is canonicalized to float32 [.05,.98].
    """
    try:
        means = np.asarray(data["means"])
        if means.ndim != 2 or means.shape[1] != 3 or len(means) == 0:
            raise ValueError("seed means must have nonempty shape (N,3)")
        n = len(means)
        shapes = {"means": (n, 3), "scales": (n, 3), "quats": (n, 4),
                  "colors": (n, 3), "opacities": (n,)}
        arrays = {key: _finite_array(data[key], shape, key) for key, shape in shapes.items()}
    except (KeyError, TypeError, IndexError):
        raise ValueError("seeds need means, scales, quats, colors and opacities arrays") from None
    if np.any(arrays["scales"] <= 0):
        raise ValueError("seed scales must be positive linear standard deviations")
    if not np.allclose(np.linalg.norm(arrays["quats"], axis=1), 1, atol=1e-4, rtol=0):
        raise ValueError("seed quats must be unit wxyz quaternions")
    if np.any((arrays["colors"] < 0) | (arrays["colors"] > 1)):
        raise ValueError("seed colors must be RGB in [0,1]")
    # Accommodate the float32 representation of the stated decimal endpoints.
    if np.any((arrays["opacities"] < 0.05 - 1e-7) | (arrays["opacities"] > 0.98 + 1e-7)):
        raise ValueError("seed opacities must be in [0.05,0.98]")
    with np.errstate(over="ignore", under="ignore"):
        result = {key: value.astype(np.float32) for key, value in arrays.items()}
    np.clip(result["opacities"], np.float32(0.05), np.float32(0.98), out=result["opacities"])
    if (not all(np.isfinite(value).all() for value in result.values())
            or np.any(result["scales"] <= 0)):
        raise ValueError("seeds must remain finite with positive scales in float32")
    return result


def image_metrics(render, target, allow, alpha=None):
    """Score every allowed static pixel, including background where geometry is absent.

    RGB must be float [0,1] in the same explicitly chosen color space. Alpha
    measures coverage separately and never gates the photometric denominator.
    PSNR is None for a perfect match so every result remains finite JSON.
    """
    render, target, allow = np.asarray(render), np.asarray(target), np.asarray(allow)
    if (render.ndim != 3 or render.shape[-1] != 3 or render.shape != target.shape
            or min(render.shape[:2]) == 0 or allow.shape != render.shape[:2] or allow.dtype != np.bool_):
        raise ValueError("metrics require matching HxWx3 RGB arrays and an HxW boolean allow mask")
    for image in (render, target):
        if image.dtype.kind != "f" or not np.isfinite(image).all() or np.any((image < 0) | (image > 1)):
            raise ValueError("metric RGB arrays must be finite floating point in [0,1]")
    count = int(allow.sum())
    if count == 0:
        raise ValueError("metrics need at least one allowed static pixel")
    residual = render.astype(np.float64)[allow] - target.astype(np.float64)[allow]
    mse = float(np.mean(residual ** 2))
    result = dict(allowed_pixels=count, mae=float(np.mean(np.abs(residual))), rmse=float(np.sqrt(mse)),
                  psnr=None if mse == 0 else float(-10 * np.log10(mse)),
                  mean_alpha=None, coverage_fraction=None, coverage_threshold=0.5)
    if alpha is not None:
        alpha = np.asarray(alpha)
        if (alpha.shape != allow.shape or alpha.dtype.kind != "f" or not np.isfinite(alpha).all()
                or np.any((alpha < 0) | (alpha > 1))):
            raise ValueError("coverage alpha must be finite HxW floating point in [0,1]")
        result["mean_alpha"] = float(np.mean(alpha[allow], dtype=np.float64))
        result["coverage_fraction"] = float(np.mean(alpha[allow] >= 0.5))
    return result
