"""Synthetic raw-ingest regressions; never reads a user's footage.

Run: python -m unittest pipeline.run.test_raw
Requires the ingest dependencies av, OpenCV, NumPy and Pillow.
"""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import av
from pipeline.ingest.ingest import CAMS
from pipeline.run import raw


REPO = Path(__file__).resolve().parents[2]


@contextlib.contextmanager
def cwd(path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class FakeClip:
    def __init__(self, camera, *, codec="h264", size=None):
        w, h = size or ((2896, 1876) if camera == "front" else (1448, 938))
        self.streams = SimpleNamespace(video=[SimpleNamespace(
            width=w, height=h, time_base=Fraction(1, 30),
            codec_context=SimpleNamespace(name=codec),
        )])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def demux(self, stream):
        for i in range(20):
            yield FakePacket(i)


class FakePacket:
    size = 1

    def __init__(self, pts):
        self.pts = pts

    def __bytes__(self):
        return bytes([self.pts])


def fake_sei(data):
    return dict(seq=data[0], speed=2.0, lat=0.0, lon=0.0, heading=90.0), True


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="dashsplat-synthetic-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clips = self.root / "clips"
        self.clips.mkdir()
        for c in CAMS:
            (self.clips / f"synthetic-{c}.mp4").write_bytes(b"synthetic")

    def inventory(self, open_clip=None, parse=fake_sei):
        if open_clip is None:
            open_clip = lambda p: FakeClip(Path(p).stem.split("-", 1)[1])
        with cwd(self.root), patch.object(raw.av, "open", side_effect=open_clip), \
                patch.object(raw, "parse_packet", side_effect=parse), \
                contextlib.redirect_stdout(io.StringIO()):
            raw.inventory(self.clips, None, self.root / "missing-rig.json")
        return json.loads((self.root / "inventory.json").read_text())

    def test_inventory_without_rig_checks_all_six_streams(self):
        result = self.inventory()
        self.assertFalse(result["calibration_available"])
        self.assertEqual(result["telemetry_counts"], dict.fromkeys(CAMS, 20))
        self.assertEqual(result["sizes"]["front"], [2896, 1876])

    def test_missing_camera(self):
        (self.clips / "synthetic-back.mp4").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete six-camera"):
            self.inventory()

    def test_codec_and_resolution(self):
        for option, error in [({"codec": "hevc"}, "unsupported codec"),
                              ({"size": (640, 480)}, "incompatible rig/resolution")]:
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, error):
                self.inventory(lambda p: FakeClip("front", **option))

    def test_non_front_stream_requires_telemetry(self):
        camera = [None]

        def open_clip(p):
            camera[0] = Path(p).stem.split("-", 1)[1]
            return FakeClip(camera[0])

        def parse(data):
            return (None, True) if camera[0] == "back" else fake_sei(data)

        with self.assertRaisesRegex(ValueError, "no usable Tesla SEI clock: synthetic back"):
            self.inventory(open_clip, parse)

    def test_nonfinite_telemetry_is_not_usable(self):
        def parse(data):
            sei, picture = fake_sei(data)
            sei["heading"] = float("nan")
            return sei, picture

        with self.assertRaisesRegex(ValueError, "no usable Tesla SEI clock"):
            self.inventory(parse=parse)


def synthetic_sei(index):
    # Tesla's marker followed by a small protobuf containing synthetic values.
    proto = bytes([8, 1, 24, index])
    for field, value in [(4, 2.0), (13, 90.0), (14, index / 100)]:
        proto += bytes([(field << 3) | 5]) + struct.pack("<f", value)
    for field in (11, 12):
        proto += bytes([(field << 3) | 1]) + struct.pack("<d", 0.0)
    payload = b"B" * 16 + b"i" + proto
    rbsp = bytes([6, 5, len(payload)]) + payload + b"\x80"
    escaped = bytearray()
    zeros = 0
    for value in rbsp:
        if zeros >= 2 and value <= 3:
            escaped.append(3)
            zeros = 0
        escaped.append(value)
        zeros = zeros + 1 if value == 0 else 0
    return b"\0\0\0\1" + escaped


def make_clip(path, size):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=15)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "tune": "zerolatency"}
        for i in range(8):
            frame = av.VideoFrame(*size, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes([64]) * plane.buffer_size)
            frame.pts = i
            for packet in stream.encode(frame):
                new = av.Packet(synthetic_sei(i) + bytes(packet))
                new.pts, new.dts = packet.pts, packet.dts
                new.time_base, new.stream = packet.time_base, stream
                out.mux(new)
        assert not stream.encode(None), "zerolatency fixture should not buffer frames"


class RunnerTests(unittest.TestCase):
    def test_real_entrypoint_ingests_without_rig_then_stops_at_calibration(self):
        with tempfile.TemporaryDirectory(prefix="dashsplat-synthetic-") as directory:
            install = Path(directory)
            (install / "pipeline").symlink_to(REPO / "pipeline", target_is_directory=True)
            (install / ".venv").symlink_to(Path(sys.prefix), target_is_directory=True)
            clips = install / "clips"
            clips.mkdir()
            front = clips / "synthetic-front.mp4"
            back = clips / "synthetic-back.mp4"
            make_clip(front, (2896, 1876))
            make_clip(back, (1448, 938))
            for c in CAMS[2:]:
                shutil.copyfile(back, clips / f"synthetic-{c}.mp4")
            cmd = [sys.executable, str(REPO / "pipeline/run/drive.py"), "run",
                   str(clips), "--name", "synthetic", "--clip", "none"]
            env = dict(os.environ, RS_INSTALL=str(install), PYTHONDONTWRITEBYTECODE="1",
                       RS_VIEWER_URL="http://127.0.0.1:1")
            for stage in ("inventory", "ingest"):
                result = subprocess.run(cmd + ["--only", stage], cwd=REPO, env=env,
                                        text=True, capture_output=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = install / "work/drives/synthetic/manifest.json"
            record = json.loads(manifest.read_text())
            self.assertEqual(record["stages"]["ingest"]["status"], "done")
            workspace = Path(record["workspace"])
            self.assertEqual(len(list((workspace / "data/drive/frames").glob("*/*.jpg"))), 48)
            result = subprocess.run(cmd + ["--only", "calibration"], cwd=REPO, env=env,
                                    text=True, capture_output=True, timeout=90)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("calibration requires a rig derived for this vehicle", result.stderr)
            record = json.loads(manifest.read_text())
            self.assertEqual(record["stages"]["inventory"]["status"], "done")
            self.assertEqual(record["stages"]["ingest"]["status"], "done")
            self.assertEqual(record["stages"]["calibration"]["status"], "failed")
            self.assertFalse((workspace / "calib/rig.json").exists())
            self.assertFalse((install / "scene").exists())


if __name__ == "__main__":
    unittest.main()
