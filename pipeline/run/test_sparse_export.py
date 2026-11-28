"""Synthetic export checks: geometry, privacy boundary and native viewer contract."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from pipeline.run.sparse_export import export_scene


class SparseExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="dashsplat-export-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.drive = self.root / "input"
        self.drive.mkdir()
        tt = np.arange(0, 18.1, 0.1)
        np.savez(self.drive / "timeline.npz", t=tt, speed=np.full(len(tt), 4.0),
                 lat=np.full(len(tt), 42), lon=np.full(len(tt), -73))
        rotation = np.asarray([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
        self.images = {}
        self.times = {}
        for i in range(10):
            name = f"front/{i:06d}.jpg"
            center = np.asarray([4.0 * i, 0, 2])
            self.images[i] = SimpleNamespace(
                name=name, has_pose=True, projection_center=lambda p=center: p,
                cam_from_world=lambda: SimpleNamespace(
                    rotation=SimpleNamespace(matrix=lambda: rotation)))
            self.times[name] = float(2 * i)
        points = {i: SimpleNamespace(
            xyz=np.asarray([i % 20, (i % 5) - 2, (i % 3) - 1]),
            color=np.asarray([100, 150, 200]), error=0.4,
            track=SimpleNamespace(length=lambda: 4)) for i in range(80)}
        self.reconstruction = SimpleNamespace(images=self.images, points3D=points)

    def test_camera_geometry_export_has_no_gps_or_guessed_rig(self):
        out = self.root / "scene"
        result = export_scene(self.reconstruction, self.drive, self.times, out)
        drive = json.loads((out / "drive.json").read_text())
        self.assertEqual(result["points"], 80)
        self.assertEqual(result["duration_s"], 18)
        self.assertTrue(result["scale_status"].startswith("telemetry-scaled"))
        self.assertAlmostEqual(drive["x"][-1], 72)
        self.assertEqual(drive["origin"], {"lat": 0, "lon": 0})
        self.assertNotIn("lat", drive)
        self.assertNotIn("lon", drive)
        self.assertFalse((out / "rig.json").exists())
        manifest = json.loads((out / "map.json").read_text())
        self.assertEqual(manifest["kind"], "sparse-preview")
        self.assertEqual(sum(t["count"] for t in manifest["tiles"]), 80)
        for tile in manifest["tiles"]:
            raw = (out / tile["file"]).read_bytes()
            header, data = raw.split(b"end_header\n", 1)
            self.assertIn(b"format binary_little_endian", header)
            self.assertEqual(len(data), tile["count"] * 14 * 4)
            self.assertTrue(np.isfinite(np.frombuffer(data, dtype="<f4")).all())
        with self.assertRaises(FileExistsError):
            export_scene(self.reconstruction, self.drive, self.times, out)

    def test_output_symlink_cannot_put_private_scene_in_checkout(self):
        link = self.root / "checkout"
        link.symlink_to(Path(__file__).resolve().parents[2], target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside the source checkout"):
            export_scene(None, self.drive, {}, link / "private-scene")

    def test_failed_mount_geometry_requires_explicit_diagnostic_export(self):
        for i in range(10):
            ref = self.images[i]
            name = f"left_pillar/{i:06d}.jpg"
            center = np.asarray([8.0 * i, 1, 2])
            self.images[10 + i] = SimpleNamespace(name=name, has_pose=True,
                projection_center=lambda p=center: p, cam_from_world=ref.cam_from_world)
            self.times[name] = float(2 * i)
        out = self.root / "failed-scene"
        with self.assertRaisesRegex(ValueError, "quality checks failed"):
            export_scene(self.reconstruction, self.drive, self.times, out)
        self.assertFalse(out.exists())
        report = export_scene(self.reconstruction, self.drive, self.times, out, diagnostic=True)
        self.assertEqual(report["quality"]["status"], "failed")
        self.assertEqual(json.loads((out / "map.json").read_text())["quality"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
