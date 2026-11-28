"""The normal road entrypoint must not substitute telemetry for missing poses."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class RoadPrerequisiteTests(unittest.TestCase):
    def test_missing_source_pose_fails_before_reading_frame_or_telemetry_inputs(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="dashsplat-road-missing-synthetic-") as td:
            root = Path(td)
            env = dict(os.environ, RS_INSTALL=td, RS=td, PYTHONPATH=str(repo),
                       PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run(
                [sys.executable, str(repo / "pipeline/run/stages.py"), "road"],
                cwd=root, env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected source trajectory missing: poses/ego_v1.npz", result.stderr)
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
