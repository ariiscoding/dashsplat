"""Synthetic body-envelope contract tests; no frames, trajectories, or road runs."""

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.common.body_envelope import load_body_envelope


def config(**changes):
    value = {
        "format": "dashsplat-body-envelope-v1",
        "coordinate_frame": "ego",
        "units": "m",
        "x_min_m": -1.2,
        "x_max_m": 4.1,
        "y_min_m": -0.7,
        "y_max_m": 1.3,
        "provenance": "Synthetic asymmetric envelope; not a vehicle measurement.",
    }
    value.update(changes)
    return value


class BodyEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        os.environ.pop("BODY_ENVELOPE_CONFIG", None)
        self.temp = tempfile.TemporaryDirectory(prefix="dashsplat-body-synthetic-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_config(self, value=None, name="body.json"):
        path = self.root / name
        path.write_text(json.dumps(config() if value is None else value))
        return path

    def test_absent_option_preserves_both_legacy_rectangles(self):
        x = np.array([-1.0, -0.99, -0.985, -0.98, 0, 3.75, 3.76])[:, None]
        y = np.array([-1.05, -1.0, -0.94, 0, 0.94, 1.0, 1.05])[None, :]
        pairs = load_body_envelope("pairs")
        ground = load_body_envelope("ground")
        np.testing.assert_array_equal(
            pairs.contains(x, y), (x > -0.99) & (x < 3.75) & (abs(y) < 0.94)
        )
        np.testing.assert_array_equal(
            ground.contains(x, y), (x > -0.98) & (x < 3.75) & (abs(y) < 1.05)
        )
        self.assertFalse(bool(pairs.contains(-0.99, 0)))
        self.assertFalse(bool(ground.contains(0, 1.05)))

    def test_explicit_configuration_is_shared_and_keeps_signed_lateral_axis(self):
        path = self.write_config()
        pairs = load_body_envelope("pairs", path=path)
        ground = load_body_envelope("ground", path=path)
        x = np.array([-1.2, -1.1, 0, 4.0, 4.1])[:, None]
        y = np.array([-1.0, -0.7, -0.6, 0, 1.0, 1.3])[None, :]
        expected = (x > -1.2) & (x < 4.1) & (y > -0.7) & (y < 1.3)
        np.testing.assert_array_equal(pairs.contains(x, y), expected)
        np.testing.assert_array_equal(ground.contains(x, y), expected)
        self.assertTrue(bool(ground.contains(0, 1.0)))
        self.assertFalse(bool(ground.contains(0, -1.0)))
        # Reflection is deliberately observable: abs(y) would lose this contract.
        self.assertNotEqual(bool(ground.contains(0, 1)), bool(ground.contains(0, -1)))

    def test_environment_selection_explicit_precedence_and_provenance(self):
        env_path = self.write_config(config(x_max_m=8.0), "environment.json")
        explicit = self.write_config()
        os.environ["BODY_ENVELOPE_CONFIG"] = str(env_path)
        self.assertEqual(load_body_envelope("ground").x_max_m, 8.0)
        envelope = load_body_envelope("ground", path=explicit)
        self.assertEqual(envelope.x_max_m, 4.1)
        self.assertEqual(Path(envelope.config_path), explicit.resolve())
        self.assertEqual(
            envelope.config_sha256, hashlib.sha256(explicit.read_bytes()).hexdigest()
        )
        record = envelope.as_record()
        self.assertEqual(record["provenance"], config()["provenance"])
        self.assertEqual(record["x_min_m"], -1.2)
        json.dumps(record, allow_nan=False)

    def test_invalid_explicit_configuration_never_falls_back(self):
        cases = [
            {"format": "wrong"},
            {"coordinate_frame": "camera"},
            {"units": "cm"},
            {"x_min_m": True},
            {"x_min_m": "-1.2"},
            {"x_min_m": None},
            {"x_min_m": float("nan")},
            {"x_max_m": float("inf")},
            {"y_min_m": -float("inf")},
            {"x_min_m": 4.1},
            {"x_min_m": 4.2},
            {"y_min_m": 1.3},
            {"y_min_m": 1.4},
            {"provenance": ""},
            {"provenance": "   "},
            {"provenance": None},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                path = self.write_config(config(**changes))
                with self.assertRaises((TypeError, ValueError)):
                    load_body_envelope("ground", path=path)
        value = config()
        del value["y_max_m"]
        with self.assertRaises((KeyError, TypeError, ValueError)):
            load_body_envelope("pairs", path=self.write_config(value))
        with self.assertRaises(FileNotFoundError):
            load_body_envelope("pairs", path=self.root / "missing.json")

    def test_drive_cache_input_binds_content_and_rejects_bad_configuration(self):
        repo = Path(__file__).resolve().parents[2]
        code = (
            "import json, sys; "
            "sys.path.insert(0, sys.argv[1]); "
            "import drive; "
            "print(json.dumps(drive.body_envelope_input()))"
        )

        def read_input():
            env = dict(os.environ, RS_INSTALL=str(self.root))
            env.pop("PYTHONPATH", None)
            return subprocess.run(
                [sys.executable, "-I", "-B", "-c", code, str(repo / "pipeline/run")],
                cwd=self.root, env=env, capture_output=True, text=True, timeout=30,
            )

        absent = read_input()
        self.assertEqual(absent.returncode, 0, absent.stderr)
        self.assertIsNone(json.loads(absent.stdout))
        path = self.write_config()
        os.environ["BODY_ENVELOPE_CONFIG"] = str(path)
        before_result = read_input()
        self.assertEqual(before_result.returncode, 0, before_result.stderr)
        before = json.loads(before_result.stdout)
        self.assertEqual(Path(before["path"]), path.resolve())
        self.assertEqual(before["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        path.write_text(json.dumps(config(y_max_m=1.4)))
        after_result = read_input()
        self.assertEqual(after_result.returncode, 0, after_result.stderr)
        after = json.loads(after_result.stdout)
        self.assertEqual(before["path"], after["path"])
        self.assertNotEqual(before["sha256"], after["sha256"])
        self.assertEqual(after["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        path.write_text(json.dumps(config(units="cm")))
        invalid = read_input()
        self.assertNotEqual(invalid.returncode, 0)


class NativeBodyEnvelopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if compiler is None:
            raise unittest.SkipTest("A C++ compiler is required for the synthetic native test")
        cls.temp = tempfile.TemporaryDirectory(prefix="dashsplat-body-native-synthetic-")
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        source = Path(__file__).resolve().with_name("ground_native.cpp")
        shim = root / "body_test.cpp"
        shim.write_text(
            '#include ' + json.dumps(str(source)) + '\n'
            'extern "C" int test_body_excluded(void *p, double lon, double lat) {\n'
            '  return static_cast<Tile *>(p)->body_excluded(lon, lat) ? 1 : 0;\n'
            '}\n'
        )
        library = root / ("body_test.dylib" if sys.platform == "darwin" else "body_test.so")
        flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        subprocess.run(
            [compiler, "-std=c++17", "-O1", *flags, str(shim), "-o", str(library)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        cls.lib = ct.CDLL(str(library))
        cls.lib.create.argtypes = [ct.c_int, ct.c_int, ct.c_int]
        cls.lib.create.restype = ct.c_void_p
        cls.lib.release.argtypes = [ct.c_void_p]
        cls.lib.release.restype = None
        cls.lib.set_body_envelope.argtypes = [ct.c_void_p] + [ct.c_double] * 4
        cls.lib.set_body_envelope.restype = ct.c_int
        cls.lib.test_body_excluded.argtypes = [ct.c_void_p, ct.c_double, ct.c_double]
        cls.lib.test_body_excluded.restype = ct.c_int

    def create(self):
        tile = self.lib.create(0, 0, 2)
        self.assertTrue(tile)
        self.addCleanup(self.lib.release, tile)
        return tile

    def contains(self, tile, x, y):
        return bool(self.lib.test_body_excluded(tile, x, y))

    def test_native_default_is_exact_and_instances_are_isolated(self):
        first, second = self.create(), self.create()
        for x in (-1.0, -0.98, -0.97, 0, 3.74, 3.75):
            for y in (-1.06, -1.05, -1.04, 0, 1.04, 1.05, 1.06):
                self.assertEqual(
                    self.contains(first, x, y),
                    -0.98 < x < 3.75 and abs(y) < 1.05,
                    (x, y),
                )
        self.assertEqual(self.lib.set_body_envelope(first, -1.2, 4.1, -0.7, 1.3), 1)
        self.assertTrue(self.contains(first, 0, 1.2))
        self.assertFalse(self.contains(first, 0, -1.0))
        self.assertFalse(self.contains(second, 0, 1.2))
        self.assertTrue(self.contains(second, 0, -1.0))

    def test_native_config_matches_python_and_strict_edges(self):
        tile = self.create()
        with tempfile.TemporaryDirectory(prefix="dashsplat-body-config-synthetic-") as temp:
            path = Path(temp) / "body.json"
            path.write_text(json.dumps(config()))
            envelope = load_body_envelope("ground", path=path)
        bounds = (
            envelope.x_min_m, envelope.x_max_m, envelope.y_min_m, envelope.y_max_m
        )
        self.assertEqual(self.lib.set_body_envelope(tile, *bounds), 1)
        for x in (-1.3, -1.2, -1.1, 0, 4.0, 4.1, 4.2):
            for y in (-1.3, -0.8, -0.7, -0.6, 0, 0.8, 1.2, 1.3, 1.4):
                self.assertEqual(self.contains(tile, x, y), bool(envelope.contains(x, y)))

    def test_invalid_setter_is_atomic_and_null_safe(self):
        tile = self.create()
        good = (-1.2, 4.1, -0.7, 1.3)
        self.assertEqual(self.lib.set_body_envelope(tile, *good), 1)
        self.assertEqual(self.lib.set_body_envelope(None, *good), 0)
        invalid = [
            (4.1, 4.1, -0.7, 1.3),
            (4.2, 4.1, -0.7, 1.3),
            (-1.2, 4.1, 1.3, 1.3),
            (-1.2, 4.1, 1.4, 1.3),
        ]
        for index in range(4):
            for value in (float("nan"), float("inf"), -float("inf")):
                bad = list(good)
                bad[index] = value
                invalid.append(bad)
        probe = ((0, 1.2), (0, -1.0), (-1.1, 0), (4.0, 0), (4.2, 0))
        before = [self.contains(tile, *p) for p in probe]
        for bounds in invalid:
            with self.subTest(bounds=bounds):
                self.assertEqual(self.lib.set_body_envelope(tile, *bounds), 0)
                self.assertEqual([self.contains(tile, *p) for p in probe], before)


if __name__ == "__main__":
    unittest.main()
