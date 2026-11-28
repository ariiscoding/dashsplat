"""Stored-rig entrypoint checks using synthetic metadata only; no frames or fits."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
NAMES = ("front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater")


class StoredCalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="dashsplat-stored-synthetic-")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.home, self.work = root / "install", root / "work"
        (self.home / "calib/masks").mkdir(parents=True)
        (self.home / "pipeline/calib").mkdir(parents=True)
        (self.work / "data/drive").mkdir(parents=True)
        # Any bootstrap import must fail, even when a caller accidentally opts in
        # to legacy configuration. A stored copy has no need for these modules.
        for module in ("deliver", "features", "ground", "solve"):
            (self.home / "pipeline/calib" / f"{module}.py").write_text(
                "raise RuntimeError('synthetic bootstrap must not load')\n"
            )
        self.rig = dict(
            cameras={name: dict(width=16, height=12, mask=f"masks/{name}.png") for name in NAMES},
            vehicle={"model": "synthetic"},
            calibration_accepted=False,
            rig_accepted=False,
            metric_accuracy_validated=False,
        )
        self.rig_path = self.home / "calib/rig.json"
        self.rig_path.write_text(json.dumps(self.rig))
        self.baseline = self.home / "synthetic-baseline.json"
        self.baseline.write_text(json.dumps(dict(rig_sha256="0"*64)))
        for name in NAMES:
            (self.home / "calib/masks" / f"{name}.png").write_bytes(b"synthetic-copy-only-mask")
        self.meta = dict(cams=list(NAMES), sizes={name: [16, 12] for name in NAMES})
        self.meta_path = self.work / "data/drive/meta.json"
        self.meta_path.write_text(json.dumps(self.meta))

    def run_stage(self, mode):
        env = dict(os.environ, RS_INSTALL=str(self.home), RS=str(self.work),
                   RUN_RIG=mode, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1",
                   RIG_BASELINE_PATH=str(self.baseline))
        env.pop("CALIB_CONFIG", None)
        env.pop("CALIB_PROFILE", None)
        return subprocess.run(
            [sys.executable, str(REPO / "pipeline/run/stages.py"), "calibration"],
            cwd=self.work, env=env, capture_output=True, text=True, timeout=30,
        )

    def test_actual_stored_stage_avoids_bootstrap_and_preserves_unaccepted_flags(self):
        result = self.run_stage("stored")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.work / "calib/rig.json").read_text()), self.rig)
        for name in NAMES:
            self.assertEqual((self.work / "calib/masks" / f"{name}.png").read_bytes(),
                             (self.home / "calib/masks" / f"{name}.png").read_bytes())
        receipt = json.loads((self.work / "work/calib/verification.json").read_text())
        self.assertEqual(receipt["selected"], "stored")
        self.assertFalse(receipt["validation_performed"])
        self.assertFalse(receipt["baseline_used"])
        self.assertEqual(receipt["installed_rig_sha256"],
                         hashlib.sha256(self.rig_path.read_bytes()).hexdigest())
        self.assertNotIn("measurements", receipt)

    def test_stored_stage_still_rejects_native_dimension_mismatch(self):
        self.meta["sizes"]["front"] = [20, 12]
        self.meta_path.write_text(json.dumps(self.meta))
        result = self.run_stage("stored")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incompatible camera roster or native resolution", result.stderr)
        self.assertFalse((self.work / "calib/rig.json").exists())

    def test_verify_does_not_silently_fall_back_to_stored(self):
        result = self.run_stage("verify")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("empirical baseline belongs to a different stored bundle", result.stderr)
        self.assertNotIn("synthetic bootstrap must not load", result.stderr)
        self.assertFalse((self.work / "calib/rig.json").exists())


if __name__ == "__main__":
    unittest.main()
