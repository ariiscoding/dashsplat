"""Capture privacy and failure checks without opening a browser."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from tools.capture_preview import CHECKOUT, capture_url, private_output, record, validate_settings


class CaptureBoundaryTests(unittest.TestCase):
    def test_capture_uses_geometry_and_removes_remote_overrides(self):
        url, scene = capture_url("http://127.0.0.1:8090/?scene=test&generated=https://example.com/a&photo=https://example.com/b&mode=generative", 2, "orbit")
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(scene, "test")
        self.assertEqual(query["mode"], ["stitched"])
        self.assertEqual(query["photo"], ["off"])
        self.assertEqual(query["capture"], ["1"])
        self.assertNotIn("generated", query)
        self.assertNotIn("cam", query)  # orbit honors scene inspection metadata
        chase, _ = capture_url("http://127.0.0.1/?scene=test", 0, "chase")
        self.assertEqual(parse_qs(urlsplit(chase).query)["cam"], ["chase"])

    def test_remote_origin_and_scene_path_are_rejected(self):
        for url in ("https://example.com/?scene=test", "http://127.0.0.1:8090/?scene=../private",
                    "http://user:password@localhost/?scene=test"):
            with self.assertRaises(ValueError):
                capture_url(url, 0, "chase")

    def test_checkout_symlink_and_existing_output_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            link = root / "checkout"
            link.symlink_to(CHECKOUT, target_is_directory=True)
            with self.assertRaises(ValueError):
                private_output(link / "recording.mp4")
            existing = root / "existing.mp4"
            existing.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                private_output(existing)
            self.assertEqual(existing.read_bytes(), b"keep")

    def test_failed_scene_cannot_produce_an_unlabelled_clip(self):
        with tempfile.TemporaryDirectory() as td, patch("tools.capture_preview.scene_manifest",
                return_value=({"tiles": [{}], "quality": {"status": "failed"}}, {"t": [0, 20]})):
            out = Path(td) / "capture.mp4"
            with self.assertRaisesRegex(ValueError, "failed geometry checks"):
                record("http://127.0.0.1/?scene=test", out)
            self.assertFalse(out.exists())

    def test_capture_is_bounded_and_even_sized(self):
        validate_settings(0, 6, 15, 960, 540)
        for args in ((0, 31, 15, 960, 540), (0, 6, 60, 960, 540),
                     (0, 6, 15, 961, 540), (float("nan"), 6, 15, 960, 540)):
            with self.assertRaises(ValueError):
                validate_settings(*args)

    def test_surface_only_manifest_reaches_time_validation(self):
        with tempfile.TemporaryDirectory() as td, patch("tools.capture_preview.scene_manifest",
                return_value=({"tiles": [], "surface": {"file": "surface.ply"}}, {"t": [0, 1]})):
            with self.assertRaisesRegex(ValueError, "outside the recorded camera path"):
                record("http://127.0.0.1/?scene=test", Path(td) / "capture.mp4", start=2)


if __name__ == "__main__":
    unittest.main()
