"""Synthetic rejection checks, independent of any private camera calibration."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pipeline.run.quality import audit_reconstruction


def fixture(drift=False, turn_drift=False, sparse=False):
    images, times = {}, {}
    base = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.]])
    for k in range(16):
        for cam in ("front", "left_pillar"):
            if sparse and cam == "left_pillar" and k >= 3:
                continue
            mount = np.array([0, 1, 0.]) if cam != "front" else np.zeros(3)
            center = np.array([4.0 * k, 0, 1.5]) + mount
            rotation = base.copy()
            if cam == "left_pillar":
                if drift:
                    center[0] *= 2
                if turn_drift:
                    rotation = Rotation.from_euler("y", k * 2, degrees=True).as_matrix() @ rotation
            name = f"{cam}/{k:06d}.jpg"
            times[name] = float(k)
            images[name] = SimpleNamespace(name=name, has_pose=True,
                projection_center=lambda p=center: p,
                cam_from_world=lambda r=rotation: SimpleNamespace(rotation=SimpleNamespace(matrix=lambda: r)))
    t = np.arange(16.)
    telemetry = dict(t=t, x=t * 4, y=t * 0, speed=t * 0 + 4)
    return SimpleNamespace(images=images), times, telemetry


class QualityTests(unittest.TestCase):
    def test_rigid_fixture_remains_unvalidated(self):
        report = audit_reconstruction(*fixture())
        self.assertEqual(report["status"], "unvalidated")
        self.assertEqual(report["reasons"], [])
        self.assertEqual(len(report["rigid_pairs"]), 1)

    def test_relative_pose_and_scale_drift_are_rejected(self):
        report = audit_reconstruction(*fixture(drift=True))
        self.assertEqual(report["status"], "failed")
        self.assertTrue(any("position is not rigid" in r for r in report["reasons"]))
        self.assertTrue(any("inconsistent scales" in r for r in report["reasons"]))

    def test_rotating_mount_is_rejected(self):
        report = audit_reconstruction(*fixture(turn_drift=True))
        self.assertEqual(report["status"], "failed")
        self.assertTrue(any("orientation is not rigid" in r for r in report["reasons"]))

    def test_insufficient_overlap_is_not_called_valid(self):
        report = audit_reconstruction(*fixture(sparse=True))
        self.assertEqual(report["status"], "unvalidated")
        self.assertEqual(report["rigid_pairs"], {})
        self.assertFalse(report["cameras"]["left_pillar"]["sufficient"])


if __name__ == "__main__":
    unittest.main()
