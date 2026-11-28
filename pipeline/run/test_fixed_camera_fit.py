"""CPU fitting checks with optional Torch; no renderer, private inputs or GPU."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

from pipeline.run.fixed_camera_fit import aggregate_metrics, bounded_packet, full_static_loss, write_ply
from pipeline.run.fitting_contract import validate_seeds


def seed_arrays():
    # Anisotropic axes and nonidentity quaternions expose accidental changes to
    # normal thickness or normal direction, not just spherical appearance.
    return dict(means=np.array([[1., 2., 3.], [-1., 0., 4.]], np.float32),
                scales=np.array([[.1, .2, .01], [.3, .15, .02]], np.float32),
                quats=np.array([[1., 0., 0., 0.], [.5, .5, .5, .5]], np.float32),
                colors=np.array([[.05, .5, .95], [.2, .8, .4]], np.float32),
                opacities=np.array([.05, .98], np.float32))


def fixture():
    arrays = seed_arrays()
    base = {key: torch.tensor(value, device="cpu") for key, value in arrays.items()}
    raw = {"tangent": torch.zeros((2, 2), device="cpu", requires_grad=True),
           "color": torch.zeros((2, 3), device="cpu", requires_grad=True),
           "opacity": torch.zeros(2, device="cpu", requires_grad=True)}
    return arrays, base, raw


def normal(quats):
    w, x, y, z = quats.unbind(-1)
    return torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x),
                        1 - 2 * (x.square() + y.square())), dim=-1)


class FixedCameraFitTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "requires optional PyTorch test dependency")
    def test_zero_parameters_reproduce_seeds_and_do_not_train_geometry(self):
        arrays, base, raw = fixture()
        packet = bounded_packet(torch, base, raw, 1.25, .15, .20)
        for key in arrays:
            np.testing.assert_array_equal(getattr(packet, key).detach().numpy(), arrays[key])
        self.assertIs(packet.means, base["means"])
        self.assertIs(packet.quats, base["quats"])
        self.assertFalse(packet.means.requires_grad)
        self.assertFalse(packet.quats.requires_grad)
        torch.testing.assert_close(normal(packet.quats), normal(base["quats"]), atol=0, rtol=0)
        loss = packet.scales.sum() + packet.colors.sum() + packet.opacities.sum()
        loss.backward()
        for value in raw.values():
            self.assertEqual(value.device.type, "cpu")
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())

    @unittest.skipIf(torch is None, "requires optional PyTorch test dependency")
    def test_large_offsets_remain_bounded_and_preserve_centers_axes_and_thickness(self):
        arrays, base, raw = fixture()
        with torch.no_grad():
            raw["tangent"].copy_(torch.tensor([[1e6, -1e6], [-1e6, 1e6]], device="cpu"))
            raw["color"].copy_(torch.tensor([[-1e6, 1e6, 1e6], [1e6, -1e6, -1e6]], device="cpu"))
            raw["opacity"].copy_(torch.tensor([-1e6, 1e6], device="cpu"))
        packet = bounded_packet(torch, base, raw, 1.25, .15, .20)
        ratios = packet.scales[:, :2] / base["scales"][:, :2]
        torch.testing.assert_close(ratios, torch.tensor([[1.25, .8], [.8, 1.25]], device="cpu"))
        self.assertTrue(torch.all((packet.colors >= 0) & (packet.colors <= 1)))
        self.assertTrue(torch.all(abs(packet.colors - base["colors"]) <= .1500001))
        self.assertTrue(torch.all((packet.opacities >= .05) & (packet.opacities <= .98)))
        self.assertTrue(torch.all(abs(packet.opacities - base["opacities"]) <= .2000001))
        torch.testing.assert_close(packet.scales[:, 2], base["scales"][:, 2], atol=0, rtol=0)
        torch.testing.assert_close(packet.means, base["means"], atol=0, rtol=0)
        torch.testing.assert_close(normal(packet.quats), normal(base["quats"]), atol=0, rtol=0)
        for key in arrays:
            np.testing.assert_array_equal(base[key].numpy(), arrays[key])
        fitted = {key: getattr(packet, key).detach().numpy() for key in arrays}
        # Includes the float32 representation of both legal alpha endpoints.
        validate_seeds(fitted)

    @unittest.skipIf(torch is None, "requires optional PyTorch test dependency")
    def test_full_static_loss_penalizes_holes_and_excludes_only_the_fixed_allow_mask(self):
        target = torch.ones((2, 2, 3), device="cpu")
        image = torch.tensor([[[1., 1., 1.], [0., 0., 0.]],
                              [[1., 1., 1.], [0., 0., 0.]]], device="cpu", requires_grad=True)
        allow = torch.ones((2, 2), dtype=torch.bool, device="cpu")
        loss = full_static_loss(torch, image, target, allow)
        self.assertAlmostEqual(float(loss.detach()), .5)
        loss.backward()
        self.assertTrue(torch.all(image.grad[:, 1] < 0))
        self.assertTrue(torch.all(image.grad[:, 0] == 0))
        image.grad = None
        allow[0, 1] = False
        loss = full_static_loss(torch, image, target, allow)
        self.assertAlmostEqual(float(loss.detach()), 1 / 3, places=6)
        loss.backward()
        self.assertTrue(torch.all(image.grad[0, 1] == 0))
        self.assertTrue(torch.all(image.grad[1, 1] < 0))

    def test_binary_ply_exports_log_scales_logit_alpha_wxyz_and_dc_color(self):
        arrays = seed_arrays()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.ply"
            write_ply(path, arrays)
            header, payload = path.read_bytes().split(b"end_header\n", 1)
            expected_fields = ["x", "y", "z", "scale_0", "scale_1", "scale_2",
                               "rot_0", "rot_1", "rot_2", "rot_3", "opacity",
                               "f_dc_0", "f_dc_1", "f_dc_2"]
            fields = [line.split()[-1] for line in header.decode().splitlines() if line.startswith("property ")]
            self.assertEqual(fields, expected_fields)
            self.assertIn(b"format binary_little_endian 1.0", header)
            self.assertIn(b"element vertex 2", header)
            data = np.frombuffer(payload, dtype="<f4").reshape(2, 14)
            self.assertTrue(np.isfinite(data).all())
            np.testing.assert_array_equal(data[:, :3], arrays["means"])
            np.testing.assert_allclose(np.exp(data[:, 3:6]), arrays["scales"], rtol=2e-7)
            np.testing.assert_array_equal(data[:, 6:10], arrays["quats"])
            np.testing.assert_allclose(1 / (1 + np.exp(-data[:, 10])), arrays["opacities"], atol=1e-7)
            np.testing.assert_allclose(.5 + .28209479177387814 * data[:, 11:14], arrays["colors"], atol=1e-7)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                write_ply(path, arrays)

    def test_aggregate_metrics_weights_pixels_and_pools_mse_before_psnr(self):
        rows = [
            dict(split="train", allowed_pixels=1, mae=1., rmse=1., psnr=0., coverage_fraction=0., mean_alpha=0.),
            dict(split="train", allowed_pixels=3, mae=0., rmse=0., psnr=None, coverage_fraction=1., mean_alpha=.8),
            dict(split="holdout", allowed_pixels=2, mae=0., rmse=0., psnr=None, coverage_fraction=1., mean_alpha=1.),
            dict(split="holdout", allowed_pixels=6, mae=0., rmse=0., psnr=None, coverage_fraction=.5, mean_alpha=.25),
        ]
        result = aggregate_metrics(rows)
        train, holdout = result["train"], result["holdout"]
        self.assertEqual(train["views"], 2)
        self.assertEqual(train["allowed_pixels"], 4)
        self.assertEqual(train["mae"], .25)
        # One erroneous pixel among four: averaging per-view RMSE or PSNR
        # would give a different answer (and perfect-view PSNR is None).
        self.assertEqual(train["rmse"], .5)
        self.assertAlmostEqual(train["psnr"], -10 * np.log10(.25))
        self.assertEqual(train["coverage_fraction"], .75)
        self.assertAlmostEqual(train["mean_alpha"], .6)
        self.assertEqual(holdout["allowed_pixels"], 8)
        self.assertEqual(holdout["mae"], 0.)
        self.assertEqual(holdout["rmse"], 0.)
        self.assertIsNone(holdout["psnr"])
        self.assertEqual(holdout["coverage_fraction"], .625)
        self.assertEqual(holdout["mean_alpha"], .4375)


if __name__ == "__main__":
    unittest.main()
