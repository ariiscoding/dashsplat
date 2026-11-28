"""Synthetic metric checks for the experimental temporal-stereo exporter."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.run.stereo_preview import run, similarity, stereo_pair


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

    def test_scene_cannot_be_written_into_checkout(self):
        checkout = Path(__file__).resolve().parents[2]
        with self.assertRaisesRegex(ValueError, "outside the source checkout"):
            run(None, None, None, checkout / "private-stereo")


if __name__ == "__main__":
    unittest.main()
