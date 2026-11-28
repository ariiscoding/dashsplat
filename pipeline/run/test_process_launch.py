"""Sandbox-denied process discovery must preserve kernel locking and child safety."""

import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drive
import transactions


class ProcessDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.warning = patch.object(drive, "_PROCESS_SCAN_WARNED", False)
        self.warning.start()
        self.addCleanup(self.warning.stop)

    def test_permission_denial_warns_once_and_can_recover(self):
        err = io.StringIO()
        with patch.object(drive.subprocess, "check_output", side_effect=[
            PermissionError(1, "Operation not permitted"),
            PermissionError(1, "Operation not permitted"),
            "987654 90.0 /tmp/python synthetic-worker.py\n",
        ]) as scan, contextlib.redirect_stderr(err):
            self.assertEqual(drive.heavy(), [])
            self.assertEqual(drive.heavy(), [])
            self.assertEqual(drive.heavy(), [dict(pid=987654, command="/tmp/python synthetic-worker.py")])
        self.assertEqual(err.getvalue().count("process scan unavailable"), 1)
        self.assertIn("legacy jobs cannot be detected", err.getvalue())
        self.assertEqual(scan.call_args.args[0][0], "/bin/ps")

    def test_unrelated_launch_and_exit_errors_are_not_suppressed(self):
        for error in (FileNotFoundError("missing executable"),
                      subprocess.CalledProcessError(2, ["/bin/ps"])):
            with self.subTest(error=type(error).__name__), patch.object(
                drive.subprocess, "check_output", side_effect=error
            ):
                with self.assertRaises(type(error)):
                    drive.heavy()

    def test_successful_scan_preserves_self_group_and_heavy_filters(self):
        text = f"{os.getpid()} 99 /tmp/python self.py\n" + "\n".join([
            "101 99 /tmp/python own-worker.py",
            "102 90 /tmp/python other.py",
            "103 0 /tmp/python /tmp/pipeline/genfill/worker.py",
            "104 99 /bin/other-process",
            "105 0 /tmp/python idle.py",
        ])
        with patch.object(drive.subprocess, "check_output", return_value=text), patch.object(
            drive.os, "getpgid", side_effect=lambda pid: 900 if pid == 101 else 901
        ):
            self.assertEqual([j["pid"] for j in drive.heavy(900)], [102, 103])

    def test_priority_worker_resumes_only_own_group_if_discovery_becomes_denied(self):
        child = Mock(pid=900)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("synthetic", 3), 0]
        err = io.StringIO()
        with patch.object(drive.subprocess, "check_output", side_effect=[
            "103 0 /tmp/python /tmp/pipeline/genfill/worker.py\n",
            PermissionError(1, "Operation not permitted"),
        ]), patch.object(drive.os, "getpgid", return_value=901), patch.object(
            drive.os, "killpg"
        ) as send, contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(drive.wait_worker(child, priority=True), 0)
        self.assertEqual([c.args for c in send.call_args_list],
                         [(900, signal.SIGSTOP), (900, signal.SIGCONT)])
        self.assertEqual(err.getvalue().count("process scan unavailable"), 1)

    def test_nonpriority_worker_never_needs_process_scan(self):
        child = Mock()
        child.wait.return_value = 0
        with patch.object(drive, "heavy", side_effect=AssertionError("unnecessary scan")):
            self.assertEqual(drive.wait_worker(child), 0)


class KernelLockTests(unittest.TestCase):
    def test_missing_ps_timestamp_does_not_bypass_live_kernel_lock(self):
        with patch.object(transactions.subprocess, "check_output", side_effect=PermissionError), patch.object(
            transactions, "boot_id", return_value="synthetic-boot"
        ):
            who = transactions.identity()
        self.assertIsNone(who["started"])
        with tempfile.TemporaryDirectory(prefix="dashsplat-lock-synthetic-") as td:
            path = Path(td) / "reconstruction.lock"
            with transactions.lock(path, False, who, stage="synthetic"):
                with self.assertRaises(BlockingIOError):
                    with transactions.lock(path, False, who, stage="contender"):
                        self.fail("live kernel lock was bypassed")
                self.assertEqual(json.loads(path.read_text())["state"], "held")
            self.assertEqual(json.loads(path.read_text())["state"], "released")
            with transactions.lock(path, False, who, stage="next"):
                self.assertEqual(json.loads(path.read_text())["stage"], "next")


if __name__ == "__main__":
    unittest.main()
