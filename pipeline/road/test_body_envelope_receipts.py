"""Synthetic receipt/cache checks; no images, arrays, pipeline imports or native build."""

import ast
import dataclasses
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_body_envelope_receipt_test_helpers", ROOT / "pipeline/common/body_envelope.py"
)
BODY = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BODY
SPEC.loader.exec_module(BODY)


def function_node(relative, name):
    tree = ast.parse((ROOT / relative).read_text())
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def calls(node, name):
    return any(
        isinstance(child, ast.Call) and ast.unparse(child.func) == name
        for child in ast.walk(node)
    )


# Load just the stdlib metadata helper, avoiding the producer's runtime imports.
_BIND_SCOPE = {"json": json, "write_body_envelope_record": BODY.write_body_envelope_record}
exec(compile(ast.Module(body=[function_node("pipeline/road/pairs.py", "bind_patch_cache")],
                        type_ignores=[]), "pairs.py:bind_patch_cache", "exec"), _BIND_SCOPE)
bind_patch_cache = _BIND_SCOPE["bind_patch_cache"]


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="body-receipt-synthetic-")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.receipt = self.work / "body-envelope.json"
        self.body = BODY.BodyEnvelope(
            -1.2, 4.1, -0.7, 1.3, "Synthetic cache fixture; not a vehicle measurement",
            config_path=str(self.work / "synthetic-config.json"), config_sha256="1" * 64,
        )

    def block(self, cache):
        block = cache / "0000.npz"
        # Deliberately opaque bytes; no array format is written or read.
        block.write_bytes(b"synthetic opaque cached block")
        return block

    def test_fresh_cache_records_the_effective_envelope(self):
        work = self.work / "fresh"
        cache = bind_patch_cache(work, self.body)
        self.assertEqual(cache, work / "patch-blocks")
        self.assertTrue(cache.is_dir())
        self.assertEqual(json.loads((work / "body-envelope.json").read_text()), self.body.as_record())

    def test_matching_cache_retains_existing_block(self):
        cache = bind_patch_cache(self.work, self.body)
        block = self.block(cache)
        before = block.read_bytes()
        self.assertEqual(bind_patch_cache(self.work, self.body), cache)
        self.assertEqual(block.read_bytes(), before)

    def test_changed_bounds_hash_path_or_provenance_reject_before_overwrite(self):
        cache = bind_patch_cache(self.work, self.body)
        block = self.block(cache)
        before = self.receipt.read_bytes(), block.read_bytes()
        changes = (
            {"y_max_m": 1.4}, {"config_sha256": "2" * 64},
            {"config_path": str(self.work / "other-synthetic-config.json")},
            {"provenance": "Different synthetic input"},
        )
        for change in changes:
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "different body envelope"):
                    bind_patch_cache(self.work, dataclasses.replace(self.body, **change))
                self.assertEqual((self.receipt.read_bytes(), block.read_bytes()), before)

    def test_removing_explicit_config_does_not_relabel_existing_blocks(self):
        cache = bind_patch_cache(self.work, self.body)
        block = self.block(cache)
        before = self.receipt.read_bytes(), block.read_bytes()
        default = BODY.BodyEnvelope(-.99, 3.75, -.94, .94, "Synthetic default receipt")
        with self.assertRaisesRegex(ValueError, "different body envelope"):
            bind_patch_cache(self.work, default)
        self.assertEqual((self.receipt.read_bytes(), block.read_bytes()), before)

    def test_unbound_or_malformed_cache_receipt_is_preserved_and_rejected(self):
        cache = self.work / "patch-blocks"
        cache.mkdir()
        block = self.block(cache)
        for data in (None, b"not json", b"null", b"{}"):
            with self.subTest(data=data):
                self.receipt.unlink(missing_ok=True)
                if data is not None:
                    self.receipt.write_bytes(data)
                with self.assertRaises(ValueError):
                    bind_patch_cache(self.work, self.body)
                self.assertEqual(self.receipt.read_bytes() if self.receipt.exists() else None, data)
                self.assertEqual(block.read_bytes(), b"synthetic opaque cached block")

    def test_empty_cache_can_be_rebound(self):
        bind_patch_cache(self.work, self.body)
        other = dataclasses.replace(self.body, y_max_m=1.4, config_sha256="2" * 64)
        bind_patch_cache(self.work, other)
        self.assertEqual(json.loads(self.receipt.read_text()), other.as_record())

    def test_successful_receipt_replace_is_complete_and_leaves_no_partial(self):
        self.receipt.write_bytes(b"old synthetic receipt")
        BODY.write_body_envelope_record(self.body, self.receipt)
        self.assertEqual(json.loads(self.receipt.read_text()), self.body.as_record())
        self.assertFalse((self.work / "body-envelope.json.partial").exists())

    def test_failed_replace_keeps_previous_receipt_and_cleans_partial(self):
        self.receipt.write_bytes(b"old synthetic receipt")
        with patch.object(BODY.os, "replace", side_effect=OSError("synthetic replace failure")):
            with self.assertRaisesRegex(OSError, "synthetic replace failure"):
                BODY.write_body_envelope_record(self.body, self.receipt)
        self.assertEqual(self.receipt.read_bytes(), b"old synthetic receipt")
        self.assertFalse((self.work / "body-envelope.json.partial").exists())

    def test_failed_encoding_keeps_previous_receipt_and_cleans_partial(self):
        self.receipt.write_bytes(b"old synthetic receipt")
        invalid = dataclasses.replace(self.body, provenance=object())
        with self.assertRaises(TypeError):
            BODY.write_body_envelope_record(invalid, self.receipt)
        self.assertEqual(self.receipt.read_bytes(), b"old synthetic receipt")
        self.assertFalse((self.work / "body-envelope.json.partial").exists())


class ProducerWiringTests(unittest.TestCase):
    def test_patch_binding_precedes_runtime_input_reads(self):
        build = function_node("pipeline/road/pairs.py", "build")
        bind = [i for i, node in enumerate(build.body) if calls(node, "bind_patch_cache")]
        inputs = [i for i, node in enumerate(build.body) if calls(node, "inputs")]
        self.assertEqual(len(bind), 1)
        self.assertEqual(len(inputs), 1)
        self.assertLess(bind[0], inputs[0])
        self.assertFalse(any(calls(node, "write_body_envelope_record") for node in build.body))

    def test_scene_receipt_follows_native_export_and_summary_completion(self):
        # Inspect ordering without importing scene or executing its array/image work.
        build = function_node("pipeline/road/scene.py", "build")
        receipt = [i for i, node in enumerate(build.body) if calls(node, "write_body_envelope_record")]
        native = [i for i, node in enumerate(build.body) if calls(node, "native")]
        export = [i for i, node in enumerate(build.body) if calls(node, "subprocess.run")]
        summary = [i for i, node in enumerate(build.body)
                   if "summary.json" in ast.unparse(node) and ".write_text(" in ast.unparse(node)]
        for milestones in (receipt, native, export, summary):
            self.assertEqual(len(milestones), 1)
        for milestone in (native, export, summary):
            self.assertLess(milestone[0], receipt[0])
        mentions = [i for i, node in enumerate(build.body) if "body-envelope.json" in ast.unparse(node)]
        self.assertEqual(mentions, receipt)


if __name__ == "__main__":
    unittest.main()
