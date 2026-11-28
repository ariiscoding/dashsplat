"""Synthetic, CPU-only validation of fitting inputs and held-out metrics."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from pipeline.run.fitting_contract import (
    FORMAT, camera_intrinsics, image_metrics, load_view, read_manifest, validate_seeds,
)


def seeds():
    return dict(means=np.array([[0., 0., 2.], [1., 0., 3.]]),
                scales=np.array([[0.1, 0.2, 0.01], [0.2, 0.1, 0.02]]),
                quats=np.array([[1., 0., 0., 0.], [0., 0., 0., 1.]]),
                colors=np.full((2, 3), 0.5), opacities=np.array([0.05, 0.98], dtype=np.float32))


def fixture(root):
    np.savez(root / "seeds.npz", **seeds())
    image = np.full((6, 8, 3), 128, dtype=np.uint8)
    mask = np.full((6, 8), 255, dtype=np.uint8)
    views = []
    for i in range(4):
        Image.fromarray(image).save(root / f"image{i}.png")
        Image.fromarray(mask).save(root / f"mask{i}.png")
        views.append(dict(id=f"view-{i}", source_id=f"capture-{i}", split="train" if i < 2 else "holdout",
                          image=f"image{i}.png", mask=f"mask{i}.png", K=[[20, 0, 4], [0, 21, 3], [0, 0, 1]],
                          world_from_camera=np.eye(4).tolist(), pixel_center="opencv_integer"))
    return dict(format=FORMAT, seeds="seeds.npz", geometry_source_ids=["capture-0", "capture-1"], views=views)


def write_manifest(root, document):
    path = root / "manifest.json"
    path.write_text(json.dumps(document))
    return path


class FittingContractTests(unittest.TestCase):
    def test_normalized_manifest_and_view_do_not_modify_declared_intrinsics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            document = fixture(root)
            original = copy.deepcopy(document)
            result = read_manifest(write_manifest(root, document))
            self.assertEqual(result["seeds"], root / "seeds.npz")
            view = result["views"][0]
            self.assertEqual(view["image"], root / "image0.png")
            self.assertEqual(view["mask"], root / "mask0.png")
            self.assertEqual(view["K"].dtype, np.float64)
            np.testing.assert_array_equal(view["K"], document["views"][0]["K"])
            rgb, allow = load_view(view)
            self.assertEqual(rgb.dtype, np.float32)
            self.assertEqual(allow.dtype, np.bool_)
            np.testing.assert_allclose(rgb, 128 / 255)
            self.assertTrue(allow.all())
            self.assertEqual(document, original)

    def test_half_pixel_conversion_preserves_the_ray_at_each_raster_sample(self):
        k = np.array([[300., 0, 123.4], [0, 280., 96.2], [0, 0, 1.]])
        original = k.copy()
        adapted = camera_intrinsics(k, "opencv_integer")
        uv = np.array([71., 43.])
        ray = np.r_[(uv - k[:2, 2]) / k[(0, 1), (0, 1)], 1.]
        projected = adapted @ ray
        np.testing.assert_allclose(projected[:2], uv + 0.5)
        np.testing.assert_array_equal(k, original)
        same = camera_intrinsics(k, "half_integer")
        np.testing.assert_array_equal(same, k)
        self.assertFalse(np.shares_memory(same, k))
        with self.assertRaisesRegex(ValueError, "pixel_center"):
            camera_intrinsics(k, "automatic")

    def test_camera_metadata_must_be_finite_rigid_pinhole_and_explicit(self):
        mutations = [
            lambda v: v.update(K=[[0, 0, 4], [0, 20, 3], [0, 0, 1]]),
            lambda v: v.update(K=[[20, 1, 4], [0, 20, 3], [0, 0, 1]]),
            lambda v: v.update(K=[[20, 0, 4], [0, 20, 3], [0, 0, 2]]),
            lambda v: v.update(K=[[float("nan"), 0, 4], [0, 20, 3], [0, 0, 1]]),
            lambda v: v.update(world_from_camera=np.diag([-1, 1, 1, 1]).tolist()),
            lambda v: v.update(world_from_camera=np.diag([2, 1, 1, 1]).tolist()),
            lambda v: v.update(world_from_camera=np.diag([1, 1, 1, 2]).tolist()),
            lambda v: v.pop("pixel_center"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = fixture(root)
            for mutate in mutations:
                document = copy.deepcopy(original)
                mutate(document["views"][0])
                with self.assertRaises(ValueError):
                    read_manifest(write_manifest(root, document))

    def test_source_groups_and_geometry_sources_cannot_leak_into_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = fixture(root)
            changes = [
                lambda d: d["views"][2].update(source_id="capture-0"),
                lambda d: d["views"][1].update(id="view-0"),
                lambda d: d["views"][2].update(split="train"),
                lambda d: d["views"][0].update(split=[]),
                lambda d: d.update(geometry_source_ids=["capture-2"]),
                lambda d: d.update(geometry_source_ids=["undeclared"]),
                lambda d: d.update(geometry_source_ids=[]),
                lambda d: d.update(geometry_source_ids=["capture-0", "capture-0"]),
            ]
            for change in changes:
                document = copy.deepcopy(original)
                change(document)
                with self.assertRaises(ValueError):
                    read_manifest(write_manifest(root, document))
            for split, first, second in [("train", 0, 1), ("holdout", 2, 3)]:
                document = copy.deepcopy(original)
                document["views"][second]["source_id"] = document["views"][first]["source_id"]
                if split == "train":
                    document["geometry_source_ids"] = [document["views"][first]["source_id"]]
                with self.assertRaisesRegex(ValueError, "two distinct source IDs"):
                    read_manifest(write_manifest(root, document))
            # Multiple crops may share a capture, provided the whole group
            # stays in one split and every view still has a unique ID.
            original["views"].append(dict(original["views"][0], id="crop-0"))
            self.assertEqual(len(read_manifest(write_manifest(root, original))["views"]), 5)

    def test_assets_and_symlink_parents_cannot_escape_the_private_manifest_root(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root, outside = Path(directory), Path(outside)
            original = fixture(root)
            (outside / "image.png").write_bytes(b"synthetic")
            (root / "linked-file.png").symlink_to(outside / "image.png")
            (root / "linked-parent").symlink_to(outside, target_is_directory=True)
            for name in ["../image.png", str(outside / "image.png"), "https://example.invalid/image.png",
                         "linked-file.png", "linked-parent/image.png", "missing.png"]:
                document = copy.deepcopy(original)
                document["views"][0]["image"] = name
                with self.assertRaises(ValueError):
                    read_manifest(write_manifest(root, document))
            (root / "checkout-manifest.json").symlink_to(Path(__file__).resolve())
            with self.assertRaisesRegex(ValueError, "outside the source checkout"):
                read_manifest(root / "checkout-manifest.json")
        with self.assertRaisesRegex(ValueError, "outside the source checkout"):
            read_manifest(Path(__file__))

    def test_relabeling_or_symlinking_a_training_image_cannot_make_a_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = fixture(root)
            (root / "renamed.png").symlink_to(root / "image0.png")
            for name in ["image0.png", "renamed.png"]:
                document = copy.deepcopy(original)
                document["views"][2]["image"] = name
                # Its ID and source ID remain distinct; resolved image identity
                # independently detects the direct train/holdout reuse.
                with self.assertRaisesRegex(ValueError, "reuse resolved image paths"):
                    read_manifest(write_manifest(root, document))

    def test_native_masks_cannot_be_coerced_resized_or_silently_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            view = read_manifest(write_manifest(root, fixture(root)))["views"][0]
            for mask in [np.full((3, 8), 255, np.uint8), np.full((6, 8, 3), 255, np.uint8),
                         np.full((6, 8), 128, np.uint8), np.zeros((6, 8), np.uint8),
                         np.full((6, 8), 255, np.uint16)]:
                Image.fromarray(mask).save(view["mask"])
                with self.assertRaises(ValueError):
                    load_view(view)
            Image.fromarray(np.full((6, 8), 255, np.uint8)).save(view["mask"])
            Image.fromarray(np.zeros((6, 8, 4), np.uint8)).save(view["image"])
            with self.assertRaisesRegex(ValueError, "RGB uint8"):
                load_view(view)

    def test_seed_physical_parameters_are_validated_and_copied(self):
        original = seeds()
        checked = validate_seeds(original)
        for key, value in checked.items():
            self.assertEqual(value.dtype, np.float32)
            self.assertFalse(np.shares_memory(value, original[key]))
        near_endpoints = validate_seeds(dict(original, opacities=np.array([0.05 - 5e-8, 0.98 + 5e-8])))
        np.testing.assert_array_equal(near_endpoints["opacities"], np.array([0.05, 0.98], np.float32))
        cases = [
            ("means", np.empty((0, 3))), ("means", [[float("nan"), 0, 1], [0, 0, 2]]),
            ("scales", [[0, .1, .1], [.1, .1, .1]]),
            ("scales", [[1e-300, .1, .1], [.1, .1, .1]]),
            ("quats", [[2, 0, 0, 0], [1, 0, 0, 0]]),
            ("colors", np.full((2, 3), 255)), ("opacities", [0.049, 0.5]),
            ("opacities", [0.5, 0.981]), ("opacities", [[.5], [.5]]),
        ]
        for key, value in cases:
            with self.assertRaises(ValueError):
                validate_seeds(dict(original, **{key: value}))

    def test_photometric_metrics_count_holes_and_keep_coverage_separate(self):
        target = np.ones((2, 2, 3), np.float32)
        render = target.copy()
        render[:, 1] = 0
        alpha = np.array([[1., 0.], [1., 0.]], np.float32)
        result = image_metrics(render, target, np.ones((2, 2), bool), alpha)
        self.assertEqual(result["allowed_pixels"], 4)
        self.assertEqual(result["mae"], 0.5)
        self.assertAlmostEqual(result["rmse"], np.sqrt(0.5))
        self.assertAlmostEqual(result["psnr"], 10 * np.log10(2))
        self.assertEqual(result["mean_alpha"], 0.5)
        self.assertEqual(result["coverage_fraction"], 0.5)
        # Neither perfect covered pixels nor alpha can remove hole errors.
        no_alpha = image_metrics(render, target, np.ones((2, 2), bool))
        self.assertEqual(no_alpha["mae"], result["mae"])
        perfect = image_metrics(target, target, np.ones((2, 2), bool))
        self.assertIsNone(perfect["psnr"])
        json.dumps(perfect, allow_nan=False)

    def test_metrics_reject_nonfinite_even_excluded_pixels_and_invalid_masks(self):
        target = np.zeros((2, 2, 3), np.float32)
        allow = np.array([[True, False], [True, True]])
        render = target.copy()
        render[0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            image_metrics(render, target, allow)
        for mask in [np.ones((2, 2), np.float32), np.zeros((2, 2), bool), np.ones((2, 3), bool)]:
            with self.assertRaises(ValueError):
                image_metrics(target, target, mask)
        for alpha in [np.full((2, 2), np.nan), np.full((2, 2), 1.1), np.ones((2, 3))]:
            with self.assertRaises(ValueError):
                image_metrics(target, target, allow, alpha)


if __name__ == "__main__":
    unittest.main()
