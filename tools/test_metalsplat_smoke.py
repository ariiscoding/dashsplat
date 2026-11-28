"""Small synthetic MetalSplat API/gradient check; no assets, training or exports.

Run only after the shared GPU is available:
    python tools/test_metalsplat_smoke.py --source /path/to/metalsplat --allow-mps

The explicit flag gates even the torch/MetalSplat imports. This module is safe to
inspect, import, or request --help from while another task owns MPS. The test
uses the physical-parameter interface consumed by pipeline/stitch/model.py:
positive linear scales, unit wxyz quaternions, alpha opacities, RGB colors,
and an OpenCV-axis world-to-camera pinhole pose. It does not import that scene
module, which reads reconstruction assets and initializes scene state.
"""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_smoke(source, *, allow_mps=False, antialias=False):
    if not allow_mps:
        raise ValueError("MPS smoke requires explicit allow_mps after the shared GPU is released")
    source = Path(source).expanduser().resolve()
    package = source / "src" / "metalsplat"
    require((package / "__init__.py").is_file(), "source must be a MetalSplat source checkout")
    sys.path.insert(0, str(source / "src"))

    # Deliberately delayed: importing this test must never initialize MPS.
    import torch
    import metalsplat
    from metalsplat import Camera, render

    require(Path(metalsplat.__file__).resolve().parent == package,
            "a different MetalSplat package was already imported")
    require(torch.backends.mps.is_available(), "MPS is unavailable")
    require(callable(getattr(torch.mps, "compile_shader", None)),
            "this PyTorch lacks torch.mps.compile_shader")

    width, height = 48, 40
    fx, fy, cx, cy = 42.0, 44.0, width / 2, height / 2
    camera_points = torch.tensor([
        [-0.35, -0.22, 2.2], [0.34, -0.16, 2.65],
        [-0.12, 0.30, 3.1], [0.27, 0.24, 3.65],
    ], dtype=torch.float32)
    # A nonidentity pose catches confusing camera-to-world with world-to-camera.
    rotation = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float32)
    center = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32)

    def leaf(value):
        return torch.as_tensor(value, dtype=torch.float32).to("mps").detach().contiguous().requires_grad_(True)

    quats = torch.tensor([[1, 0.2, -0.1, 0.3], [0.9, -0.25, 0.15, 0.1],
                          [0.8, 0.13, 0.28, -0.2], [0.75, 0.3, -0.4, 0.1]], dtype=torch.float32)
    quats = quats / quats.norm(dim=1, keepdim=True)
    parameters = {
        "means": leaf(camera_points @ rotation + center),
        "scales": leaf([[0.12, 0.06, 0.035], [0.055, 0.14, 0.045],
                        [0.13, 0.075, 0.04], [0.09, 0.05, 0.15]]),
        "quats": leaf(quats),
        "opacities": leaf([0.65, 0.55, 0.7, 0.45]),
        "colors": leaf([[0.8, 0.15, 0.1], [0.15, 0.75, 0.2],
                        [0.1, 0.25, 0.85], [0.7, 0.6, 0.15]]),
    }
    model = SimpleNamespace(**parameters, sh_degree=0)
    camera = Camera(rotation.to("mps"), (-rotation @ center).to("mps"),
                    fx, fy, cx, cy, width, height)
    background = torch.tensor([0.02, 0.03, 0.05], dtype=torch.float32, device="mps")
    aux = render(model, camera, near=0.25, eps2d=0.18, antialias=antialias,
                 background=background, return_aux=True)
    torch.mps.synchronize()

    require(tuple(aux.image.shape) == (height, width, 3), "unexpected RGB shape")
    require(tuple(aux.means2d.shape) == (4, 2), "unexpected projected-center shape")
    for name in ("image", "means2d", "valid", "final_T", "depth", "radii"):
        require(bool(torch.isfinite(getattr(aux, name)).all().item()), f"nonfinite {name}")
    require(bool((aux.valid > 0).all().item()), "synthetic visible Gaussians were culled")
    require(bool((aux.radii > 0).all().item()), "visible Gaussians have no footprint")
    expected = camera_points[:, :2] / camera_points[:, 2:]
    expected = expected * torch.tensor([fx, fy]) + torch.tensor([cx, cy])
    require(torch.allclose(aux.means2d.detach().cpu(), expected, atol=2e-4, rtol=0),
            "projection disagrees with OpenCV world-to-camera convention")
    require(torch.allclose(camera.position.detach().cpu(), center, atol=1e-6, rtol=0),
            "camera center is not the inverse of the supplied pose")
    rgb = aux.image.detach().cpu()
    require(float(rgb.min()) >= -1e-6 and float(rgb.max()) <= 1 + 1e-6, "RGB escaped [0,1]")
    require(float((rgb - background.cpu()).abs().max()) > 0.01, "render contains only background")
    require(bool(((aux.final_T >= 0) & (aux.final_T <= 1)).all().item()), "invalid transmittance")
    require(aux.image.requires_grad, "RGB is not differentiable")
    for name in ("depth", "final_T", "valid", "radii"):
        require(not getattr(aux, name).requires_grad, f"{name} incorrectly advertises a gradient")

    # Spatial/channel asymmetry and anisotropic splats exercise rotation and
    # geometry gradients; isotropic spheres would make quaternion gradients zero.
    x = (torch.arange(width, device="mps", dtype=torch.float32) + 0.5) / width
    y = (torch.arange(height, device="mps", dtype=torch.float32) + 0.5) / height
    weight = (0.25 + 0.7 * x[None, :] + 0.4 * y[:, None]
              + 1.1 * x[None, :].square() + 0.9 * x[None, :] * y[:, None])[:, :, None]
    channels = torch.tensor([0.8, 1.1, 1.4], dtype=torch.float32, device="mps")
    loss = (aux.image.square() * weight * channels).mean() + 0.2 * (aux.image * weight).mean()
    loss.backward()
    torch.mps.synchronize()
    gradient_l1 = {}
    for name, value in parameters.items():
        require(value.grad is not None, f"missing {name} gradient")
        require(tuple(value.grad.shape) == tuple(value.shape), f"wrong {name} gradient shape")
        require(bool(torch.isfinite(value.grad).all().item()), f"nonfinite {name} gradient")
        gradient_l1[name] = float(value.grad.abs().sum().item())
        require(gradient_l1[name] > 1e-9, f"{name} has no usable gradient in the synthetic scene")
    require(aux.means2d.grad is not None and bool(torch.isfinite(aux.means2d.grad).all().item()),
            "projected-center retained gradient is missing or nonfinite")
    return {"device": "mps", "gaussians": 4, "image_shape": [height, width, 3],
            "antialias": antialias, "forward_backward_passes": 1, "optimizer_steps": 0,
            "loss": float(loss.detach().item()), "gradient_l1": gradient_l1,
            "rgb_range": [float(rgb.min()), float(rgb.max())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="path to the isolated MetalSplat checkout")
    parser.add_argument("--allow-mps", action="store_true", help="explicit shared-GPU release gate")
    parser.add_argument("--antialias", action="store_true", help="also exercise Mip-Splatting opacity compensation")
    args = parser.parse_args()
    if not args.allow_mps:
        parser.error("--allow-mps is required after the shared GPU is released")
    print(json.dumps(run_smoke(args.source, allow_mps=True, antialias=args.antialias), allow_nan=False))


if __name__ == "__main__":
    main()
