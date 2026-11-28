"""Synthetic geometric checks for depth fusion, independent of model output."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.run.depth_preview import cross_view_support, display_frame, path_yaw, resampled_scales, run, unproject, validate, write_surfaces


def plane():
    n, h, w = 4, 64, 96
    K = np.tile(np.array([[90., 0, 47.5], [0, 90., 31.5], [0, 0, 1]]), (n, 1, 1))
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = np.arange(n) * 0.2
    return dict(images=np.full((n, h, w, 3), 120, np.uint8),
                depth=np.full((n, h, w), 6, np.float32),
                confidence=np.ones((n, h, w), np.float32),
                mask=np.ones((n, h, w), bool), intrinsics=K,
                world_from_camera=T, timestamps=np.arange(n, dtype=float))


class DepthPreviewTests(unittest.TestCase):
    def test_consistent_plane_support_and_inconsistent_depth_rejection(self):
        p = plane()
        xyz = unproject(p["depth"][0], p["intrinsics"][0], p["world_from_camera"][0])[10:-10, 20:-20].reshape(-1, 3)
        support, error = cross_view_support(0, xyz, p["depth"], p["mask"], p["intrinsics"], p["world_from_camera"])
        self.assertTrue(np.all(support == 3))
        self.assertLess(float(error.max()), 1e-6)
        p["depth"][1:] = 8
        support, _ = cross_view_support(0, xyz, p["depth"], p["mask"], p["intrinsics"], p["world_from_camera"])
        self.assertFalse(support.any())

    def test_duplicate_view_is_not_independent_support(self):
        p = plane()
        p["world_from_camera"][:] = np.eye(4)
        xyz = unproject(p["depth"][0], p["intrinsics"][0], p["world_from_camera"][0]).reshape(-1, 3)
        support, _ = cross_view_support(0, xyz, p["depth"], p["mask"], p["intrinsics"], p["world_from_camera"])
        self.assertFalse(support.any())
        with self.assertRaisesRegex(ValueError, "baseline"):
            validate(p)

    def test_nonrigid_pose_rejected(self):
        p = plane()
        p["world_from_camera"][2, 0, 0] = 1.2
        with self.assertRaisesRegex(ValueError, "rigid"):
            validate(p)

    def test_lower_intrinsics_skew_is_not_silently_ignored(self):
        p = plane()
        p["intrinsics"][1, 1, 0] = 0.1
        with self.assertRaisesRegex(ValueError, "zero-skew"):
            validate(p)

    def test_near_duplicate_rays_are_not_independent_support(self):
        p = plane()
        p["world_from_camera"][:, 0, 3] = np.arange(4) * 0.001
        xyz = unproject(p["depth"][0], p["intrinsics"][0], p["world_from_camera"][0])[10:-10, 20:-20].reshape(-1, 3)
        support, _ = cross_view_support(0, xyz, p["depth"], p["mask"], p["intrinsics"], p["world_from_camera"])
        self.assertFalse(support.any())

    def test_rotated_camera_plane_round_trip_support(self):
        p = plane()
        n, h, w = p["depth"].shape
        v, u = np.indices((h, w))
        for i, angle in enumerate([-4, -1, 2, 5]):
            R = Rotation.from_euler("y", angle, degrees=True).as_matrix()
            p["world_from_camera"][i, :3, :3] = R
            K = p["intrinsics"][i]
            rays = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))), -1)
            # Analytic intersection with world z=6, independent of unproject().
            world_directions = rays @ R.T
            p["depth"][i] = 6 / world_directions[:, :, 2]
        # Common overlap remains away from all four rotated image borders.
        points = unproject(p["depth"][0], p["intrinsics"][0], p["world_from_camera"][0])[12:-12, 30:-30].reshape(-1, 3)
        self.assertTrue(np.allclose(points[:, 2], 6, atol=1e-5))
        count, error = cross_view_support(0, points, p["depth"], p["mask"], p["intrinsics"], p["world_from_camera"])
        self.assertTrue(np.all(count == n - 1))
        self.assertLess(float(error.max()), 0.002)

    def test_cancelling_up_directions_fail_explicitly(self):
        p = plane()
        p["world_from_camera"][2:, :3, :3] = Rotation.from_euler("x", 180, degrees=True).as_matrix()
        with self.assertRaisesRegex(ValueError, "up directions cancel"):
            display_frame(p["world_from_camera"])

    def test_travel_heading_holds_stops_and_ignores_small_pose_jitter(self):
        path = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0],
                         [1.00001, 0.00001, 0], [1, 0, 0], [1, 1, 0], [1, 1, 0]])
        times = np.array([0, 0.25, 0.75, 1, 1.5, 2, 3])
        expected = np.array([0, 0, 0, 0, 0, np.pi / 2, np.pi / 2])
        for scale in (1e-6, 1, 1e6):
            self.assertTrue(np.allclose(path_yaw(path * scale, times), expected))
        self.assertTrue(np.allclose(path_yaw(path, times * 10), expected))

    def test_travel_heading_is_continuous_across_angle_wrap(self):
        angles = np.deg2rad([179, -179])
        steps = np.c_[np.cos(angles), np.sin(angles), np.zeros(2)]
        path = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
        self.assertTrue(np.allclose(path_yaw(path, np.arange(3)), np.deg2rad([179, 179, 181])))

    def test_no_horizontal_travel_has_no_invented_heading(self):
        path = np.array([[2, 3, 0], [2, 3, 1], [2, 3, 2]])
        with self.assertRaisesRegex(ValueError, "no meaningful horizontal movement"):
            path_yaw(path, np.arange(3))
        with self.assertRaisesRegex(ValueError, "increasing timestamps"):
            path_yaw(path, np.array([0, 0, 1]))

    def test_ply_preserves_anisotropic_surface_orientation(self):
        basis = Rotation.from_euler("xyz", [25, -30, 40], degrees=True).as_matrix()[None]
        scales = np.array([[0.2, 0.1, 0.01]])
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "surface.ply"
            write_surfaces(file, np.array([[1, 2, 3]]), np.array([[20, 100, 230]]), scales, basis)
            data = file.read_bytes().split(b"end_header\n", 1)[1]
            row = np.frombuffer(data, dtype="<f4").reshape(1, 14)[0]
            recovered = Rotation.from_quat(row[[7, 8, 9, 6]]).as_matrix()
            self.assertTrue(np.allclose(recovered[:, 2], basis[0, :, 2], atol=1e-6))
            self.assertTrue(np.allclose(np.exp(row[3:6]), scales[0], atol=1e-6))
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)

    def test_decimated_plane_keeps_tangent_coverage_without_normal_inflation(self):
        scales = np.array([[0.0065, 0.0065, 0.002], [0.0065, 0.0065, 0.002],
                           [0.12, 0.09, 0.008]])
        resized = resampled_scales(scales, np.array([16, 1, 12]), voxel=0.06)
        # A half-cell gap is invisible with the old pixel footprint, but has
        # substantial coverage from the resampled tangent Gaussian.
        alpha_before = 0.85 * np.exp(-0.5 * (0.03 / scales[0, 0]) ** 2)
        alpha_after = 0.85 * np.exp(-0.5 * (0.03 / resized[0, 0]) ** 2)
        self.assertLess(alpha_before, 0.001)
        self.assertGreater(alpha_after, 0.4)
        self.assertTrue(np.array_equal(resized[:, 2], scales[:, 2]))
        self.assertTrue(np.array_equal(resized[1], scales[1]))
        self.assertTrue(np.array_equal(resized[2], scales[2]))
        self.assertTrue(np.all(resized >= scales))

    def test_plane_export_is_explicitly_unvalidated_and_private(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "prediction.npz", **plane())
            (root / "scene").mkdir(mode=0o755)
            summary = run(root / "prediction.npz", root / "scene", stride=1, voxel=0.02)
            self.assertGreater(summary["points"], 1000)
            self.assertEqual(summary["quality"]["status"], "unvalidated")
            scene = json.loads((root / "scene/map.json").read_text())
            self.assertEqual(sum(tile["count"] for tile in scene["tiles"]), summary["points"])
            drive = json.loads((root / "scene/drive.json").read_text())
            # This fixture's optical axis is perpendicular to its travel path.
            # Exported travel heading must not assume a front-facing lens.
            self.assertTrue(np.allclose(drive["yaw"], 0))
            self.assertFalse((root / "scene/rig.json").exists())
            self.assertEqual((root / "scene").stat().st_mode & 0o777, 0o700)
            self.assertEqual((root / "scene/drive.json").stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                run(root / "prediction.npz", root / "scene")
        with self.assertRaisesRegex(ValueError, "outside"):
            run(None, Path(__file__).resolve().parents[2] / "scene")


if __name__ == "__main__":
    unittest.main()
