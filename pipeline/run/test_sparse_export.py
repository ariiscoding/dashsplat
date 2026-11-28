"""Synthetic export checks: geometry, privacy boundary and native viewer contract."""

import json
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.run.sparse_export import export_scene, fixed_rig_scale_receipt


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

    def test_preserved_rig_units_do_not_apply_telemetry_scale(self):
        declaration = dict(units="meters", accuracy_validated=False,
                           fixed_rig_scale_source="independent training measurement")
        out = self.root / "preserved"
        with patch("pipeline.run.sparse_export.fixed_rig_scale_receipt", return_value=declaration):
            result = export_scene(self.reconstruction, self.drive, self.times, out,
                                  scale_mode="preserve-rig", rig_scale_provenance="receipt.json")
        drive = json.loads((out / "drive.json").read_text())
        self.assertEqual(result["scale_applied"], 1.)
        self.assertEqual(result["telemetry_diagnostic_scale"], 2.)
        self.assertAlmostEqual(drive["x"][-1], 36.)
        self.assertFalse(result["calibrated_vehicle_rig"])
        self.assertFalse(result["rig_scale"]["accuracy_validated"])

    def test_rig_scale_receipt_binds_all_model_files_and_retains_scale_origin(self):
        model = self.root / "model"
        model.mkdir()
        names = ("cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin")
        for name in names:
            (model / name).write_bytes(name.encode())
        declaration = dict(format="dashsplat-fixed-rig-scale-v1", units="meters",
                           fit_telemetry_used=False, fixed_rig_sha256="a" * 64,
                           fixed_rig_scale_source="separate training telemetry",
                           model_sha256={name: hashlib.sha256((model / name).read_bytes()).hexdigest()
                                         for name in names})
        receipt = self.root / "receipt.json"
        receipt.write_text(json.dumps(declaration))
        result = fixed_rig_scale_receipt(model, receipt)
        self.assertEqual(result["fixed_rig_scale_source"], declaration["fixed_rig_scale_source"])
        self.assertFalse(result["accuracy_validated"])
        (model / "rigs.bin").write_bytes(b"different fixed camera mount")
        with self.assertRaisesRegex(ValueError, "does not match"):
            fixed_rig_scale_receipt(model, receipt)
        declaration["fit_telemetry_used"] = True
        receipt.write_text(json.dumps(declaration))
        with self.assertRaisesRegex(ValueError, "without fit telemetry"):
            fixed_rig_scale_receipt(model, receipt)

    def test_preserved_scale_fails_closed_without_provenance(self):
        with self.assertRaisesRegex(ValueError, "private rig-scale receipt"):
            export_scene(self.reconstruction, self.drive, self.times, self.root / "missing",
                         scale_mode="preserve-rig")
        with self.assertRaisesRegex(ValueError, "requires preserve-rig"):
            export_scene(self.reconstruction, self.drive, self.times, self.root / "ambiguous",
                         rig_scale_provenance="receipt.json")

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
