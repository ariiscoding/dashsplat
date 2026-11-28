"""Synthetic metric checks for the experimental temporal-stereo exporter."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from pipeline.run.stereo_preview import load_allow_mask, run, similarity, stereo_pair


class StereoPreviewTests(unittest.TestCase):
    def test_rectified_plane_depth_with_either_baseline_sign(self):
        with tempfile.TemporaryDirectory(prefix="dashsplat-stereo-test-") as root:
            root = Path(root)
            image = np.random.default_rng(42).integers(0, 256, (240, 320, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "a.png"), image)
            camera = SimpleNamespace(model_name="SIMPLE_RADIAL", params=[200, 160, 120, 0],
                                     width=320, height=240)

            def frame(name, x):
                pose = np.c_[np.eye(3), [-x, 0, 0]]
                return SimpleNamespace(name=name, projection_center=lambda: np.array([x, 0, 0]),
                    cam_from_world=lambda: SimpleNamespace(matrix=lambda: pose))

            for baseline in (0.2, -0.2):
                with self.subTest(baseline=baseline):
                    second = np.zeros_like(image)
                    if baseline > 0:
                        second[:, :-10] = image[:, 10:]
                    else:
                        second[:, 10:] = image[:, :-10]
                    cv2.imwrite(str(root / "b.png"), second)
                    xyz, rgb, report = stereo_pair(frame("a.png", 0), frame("b.png", baseline),
                                                  camera, root, 1)
                    self.assertGreater(len(xyz), 1000)
                    self.assertEqual(xyz.shape, rgb.shape)
                    self.assertLess(np.median(abs(xyz[:, 2] - 4)), 0.05)
                    self.assertLessEqual(report["median_lr_error_px"], 1)

    def test_similarity_recovers_transform_and_rejects_collinear_path(self):
        source = np.random.default_rng(7).normal(size=(20, 3))
        rotation = Rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_matrix()
        offset = np.array([2, 3, -1.])
        target = source @ rotation.T * 2.4 + offset
        r, scale, t, error = similarity(source, target)
        np.testing.assert_allclose(r, rotation, atol=1e-10)
        np.testing.assert_allclose(t, offset, atol=1e-10)
        self.assertAlmostEqual(scale, 2.4)
        self.assertLess(error, 1e-10)
        line = np.c_[np.arange(10), np.zeros((10, 2))]
        with self.assertRaisesRegex(ValueError, "collinear"):
            similarity(line, line)

    def test_fisheye_plane_generated_by_colmap_recovers_depth(self):
        # Generate distorted observations with COLMAP, independently of the
        # OpenCV rectification implementation under test.
        camera = pycolmap.Camera(model="RADIAL_FISHEYE", width=320, height=240,
                                params=[200, 160, 120, 0.04, -0.008])
        yy, xx = np.indices((240, 320))
        rays = camera.cam_from_img(np.c_[xx.ravel(), yy.ravel()].astype(float)).reshape(240, 320, 2)
        texture = np.random.default_rng(12).integers(0, 256, (1000, 1000, 3), dtype=np.uint8)
        texture = cv2.GaussianBlur(texture, (3, 3), 0.5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def frame(name, x):
                world = rays * 4 + np.array([x, 0])
                image = cv2.remap(texture, (world[:, :, 0] * 80 + 500).astype(np.float32),
                                 (world[:, :, 1] * 80 + 500).astype(np.float32), cv2.INTER_LINEAR)
                cv2.imwrite(str(root / name), image)
                pose = np.c_[np.eye(3), [-x, 0, 0]]
                return SimpleNamespace(name=name, projection_center=lambda: np.array([x, 0, 0]),
                    cam_from_world=lambda: SimpleNamespace(matrix=lambda: pose))

            for baseline in (0.4, -0.4):
                with self.subTest(baseline=baseline):
                    xyz, _, _ = stereo_pair(frame("a.png", 0), frame("b.png", baseline), camera, root, 1)
                    self.assertGreater(len(xyz), 1000)
                    self.assertLess(np.median(abs(xyz[:, 2] - 4)), 0.08)
                    self.assertLess(np.percentile(abs(xyz[:, 2] - 4), 90), 0.15)
                    masks = root / "masks"
                    masks.mkdir(exist_ok=True)
                    allow = np.full((240, 320), 255, np.uint8)
                    cv2.imwrite(str(masks / "a.png.png"), allow)
                    allow[:, 120:180] = 0
                    cv2.imwrite(str(masks / "b.png.png"), allow)
                    filtered, _, _ = stereo_pair(frame("a.png", 0), frame("b.png", baseline), camera, root, 1, masks=masks)
                    self.assertGreater(len(filtered), 500)
                    self.assertLess(len(filtered), len(xyz))
                    pixels_b = camera.img_from_cam(filtered - np.array([baseline, 0, 0]))
                    self.assertFalse(np.any((pixels_b[:, 0] >= 120) & (pixels_b[:, 0] < 180)))

    def test_second_view_exclusion_removes_corresponding_world_points(self):
        with tempfile.TemporaryDirectory(prefix="dashsplat-stereo-mask-test-") as directory:
            root = Path(directory)
            masks = root / "masks"
            masks.mkdir()
            image = np.random.default_rng(9).integers(0, 256, (240, 320, 3), dtype=np.uint8)
            second = np.zeros_like(image)
            second[:, :-10] = image[:, 10:]
            for name, data in [("a.png", image), ("b.png", second)]:
                cv2.imwrite(str(root / name), data)
            camera = SimpleNamespace(model_name="SIMPLE_RADIAL", params=[200, 160, 120, 0], width=320, height=240)

            def frame(name, x):
                pose = np.c_[np.eye(3), [-x, 0, 0]]
                return SimpleNamespace(name=name, projection_center=lambda: np.array([x, 0, 0]),
                    cam_from_world=lambda: SimpleNamespace(matrix=lambda: pose))

            a, b = frame("a.png", 0), frame("b.png", 0.2)
            original, _, _ = stereo_pair(a, b, camera, root, 1)
            first_mask = np.full((240, 320), 255, np.uint8)
            second_mask = first_mask.copy()
            second_mask[:, 180:225] = 0
            cv2.imwrite(str(masks / "a.png.png"), first_mask)
            cv2.imwrite(str(masks / "b.png.png"), second_mask)
            xyz, _, report = stereo_pair(a, b, camera, root, 1, masks=masks)
            self.assertGreater(len(xyz), 1000)
            self.assertLess(len(xyz), len(original))
            right_x = 200 * (xyz[:, 0] - 0.2) / xyz[:, 2] + 160
            self.assertFalse(np.any((right_x >= 180) & (right_x < 225)))
            self.assertGreater(report["masked_consistent_samples"], 0)
            # Excluding the complete second image must not fall back to unmasked
            # geometry merely because the first image is fully allowed.
            cv2.imwrite(str(masks / "b.png.png"), np.zeros_like(second_mask))
            empty, _, report = stereo_pair(a, b, camera, root, 1, masks=masks)
            self.assertEqual(len(empty), 0)
            self.assertEqual(report["points"], 0)

    def test_mask_contract_rejects_missing_misaligned_and_nonbinary_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "missing"):
                load_allow_mask(root, "a.jpg", (20, 30))
            for mask in [np.ones((10, 30), np.uint8) * 255,
                         np.ones((20, 30, 3), np.uint8) * 255,
                         np.ones((20, 30), np.uint16) * 255,
                         np.ones((20, 30), np.uint8) * 128]:
                cv2.imwrite(str(root / "a.jpg.png"), mask)
                with self.assertRaises(ValueError):
                    load_allow_mask(root, "a.jpg", (20, 30))
            for name in ["../a.jpg", "/tmp/a.jpg"]:
                with self.assertRaisesRegex(ValueError, "inside"):
                    load_allow_mask(root, name, (20, 30))

    def test_scene_cannot_be_written_into_checkout(self):
        checkout = Path(__file__).resolve().parents[2]
        with self.assertRaisesRegex(ValueError, "outside the source checkout"):
            run(None, None, None, checkout / "private-stereo")


if __name__ == "__main__":
    unittest.main()
