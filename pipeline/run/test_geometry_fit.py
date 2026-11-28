"""CPU-only camera and private-bundle checks; synthetic inputs, no Torch/GPU."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from pipeline.run.fitting_contract import FORMAT, camera_intrinsics
from pipeline.run.geometry_fit import load_bundle, preflight_scale_bounds, resolve_scale_bounds, unproject_pixels


def fixture(root):
    seeds = dict(means=np.array([[0., 0., 2.], [.3, .1, 3.]]),
                 scales=np.array([[.1, .2, .02], [.2, .1, .03]]),
                 quats=np.array([[1., 0., 0., 0.], [1., 0., 0., 0.]]),
                 colors=np.full((2, 3), .5), opacities=np.full(2, .5))
    np.savez(root / "seeds.npz", **seeds)
    np.savez(root / "origins.npz", kind=np.array([0, 1], np.uint8))
    views = []
    for i in range(4):
        Image.fromarray(np.full((6, 8, 3), 60 + i, np.uint8)).save(root / f"image{i}.png")
        Image.fromarray(np.full((6, 8), 255, np.uint8)).save(root / f"mask{i}.png")
        pose = np.eye(4)
        pose[0, 3] = i * .2
        views.append(dict(id=f"view-{i}", source_id=f"capture-{i}",
            split="train" if i < 2 else "holdout", image=f"image{i}.png", mask=f"mask{i}.png",
            K=[[20, 0, 3.7], [0, 21, 2.8], [0, 0, 1]],
            world_from_camera=pose.tolist(), pixel_center="opencv_integer"))
    priors = dict(view_ids=np.array(["view-0", "view-1"]),
                  depth=np.full((2, 6, 8), 3., np.float32),
                  component=np.zeros((2, 6, 8), np.int8),
                  road=np.zeros((2, 6, 8), bool), sky=np.zeros((2, 6, 8), bool))
    priors["depth"][0, 0, 0] = 0
    priors["component"][0, 0, 0] = -1
    priors["component"][1, 2, 2] = 1
    priors["road"][1, 2, 2] = True
    np.savez(root / "priors.npz", **priors)
    document = dict(format=FORMAT, seeds="seeds.npz", seed_origins="origins.npz",
                    training_priors="priors.npz", geometry_source_ids=["capture-0", "capture-1"],
                    views=views)
    path = root / "manifest.json"
    path.write_text(json.dumps(document))
    return path, document, seeds, priors


class GeometryFitTests(unittest.TestCase):
    def test_absent_scale_option_preserves_legacy_formulas_and_acceptance(self):
        scales = np.array([[.02, .03, .04], [.07, .08, .09]])
        for spacing, extent in ((.01, 2.), (.5, .1)):
            result = resolve_scale_bounds(spacing, extent, scales)
            self.assertEqual(result["minimum_scale_model_units"], spacing * .01)
            self.assertEqual(result["split_scale_model_units"], max(.01 * extent, spacing))
            self.assertEqual(result["max_scale_model_units"], max(.1 * extent, float(np.quantile(scales.max(1), .99)) * 2))
            self.assertIsNone(result["scale_bound_ceilings"])
        # The second legacy case has split > maximum. Explicit-contract
        # coherence checks must not retrospectively reject absent options.
        self.assertGreater(result["split_scale_model_units"], result["max_scale_model_units"])

    def test_explicit_ceilings_prevent_whole_path_growth_and_never_raise_defaults(self):
        scales = np.array([[.05, .08, .1], [.04, .07, .1]])
        ceilings = dict(split_sigma_ceiling_model_units=.02, max_sigma_ceiling_model_units=.2)
        near = resolve_scale_bounds(.02, 1., scales, ceilings)
        far = resolve_scale_bounds(.02, 20., scales, ceilings)
        for key in ("minimum_scale_model_units", "split_scale_model_units", "max_scale_model_units"):
            self.assertEqual(near[key], far[key])
        self.assertGreater(far["default_split_scale_model_units"], near["default_split_scale_model_units"])
        self.assertGreater(far["default_max_scale_model_units"], near["default_max_scale_model_units"])
        loose = resolve_scale_bounds(.02, 1., scales,
            dict(split_sigma_ceiling_model_units=10., max_sigma_ceiling_model_units=20.))
        self.assertEqual(loose["split_scale_model_units"], near["default_split_scale_model_units"])
        self.assertEqual(loose["max_scale_model_units"], near["default_max_scale_model_units"])

    def test_explicit_scale_contract_rejects_invalid_or_incoherent_bounds_and_large_seeds(self):
        good = dict(split_sigma_ceiling_model_units=.02, max_sigma_ceiling_model_units=.2)
        scales = np.full((2, 3), .1)
        invalid = [{}, [], {"max_sigma_ceiling_model_units": .2}, dict(good, typo=.1)]
        invalid += [dict(good, max_sigma_ceiling_model_units=value)
                    for value in (True, 0, -1, float("inf"), float("nan"), ".2")]
        invalid += [dict(good, split_sigma_ceiling_model_units=.2),
                    dict(good, split_sigma_ceiling_model_units=.0001)]
        for config in invalid:
            with self.subTest(config=config), self.assertRaises(ValueError):
                resolve_scale_bounds(.02, 1., scales, config)
        with self.assertRaisesRegex(ValueError, "effective split"):
            resolve_scale_bounds(.2, .1, np.full((2, 3), .01), good)
        with self.assertRaisesRegex(ValueError, "initial seed sigma"):
            resolve_scale_bounds(.02, 1., np.array([[.01, .02, .21]]), good)
        # Decimal contract values tolerate only float32 representation noise.
        tight = dict(good, max_sigma_ceiling_model_units=.1)
        resolve_scale_bounds(.02, 1., np.full((2, 3), .1, np.float32), tight)
        with self.assertRaisesRegex(ValueError, "initial seed sigma"):
            resolve_scale_bounds(.02, 1., np.full((2, 3), .1001, np.float32), tight)

    def test_scale_preflight_uses_only_train_geometry_and_validates_before_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, document, _, _ = fixture(root)
            _, seeds, _, views, train, _ = load_bundle(path)
            expected = preflight_scale_bounds(seeds, train)
            # An unrelated heldout camera must not alter any scale statistic.
            document["views"][2]["world_from_camera"][0][3] = 100000.
            path.write_text(json.dumps(document))
            _, seeds, _, _, train, _ = load_bundle(path)
            self.assertEqual(preflight_scale_bounds(seeds, train), expected)
            document["scale_bounds"] = dict(split_sigma_ceiling_model_units=.1,
                                             max_sigma_ceiling_model_units=.4)
            document["_resolved_scale_bounds"] = {"max_scale_model_units": 100000.}
            path.write_text(json.dumps(document))
            manifest, _, _, _, _, _ = load_bundle(path)
            resolved = manifest["_resolved_scale_bounds"]
            self.assertEqual(resolved["split_scale_model_units"], .1)
            self.assertLessEqual(resolved["max_scale_model_units"], .4)
            self.assertEqual(resolved["scale_bound_ceilings"], document["scale_bounds"])
            document["scale_bounds"]["max_sigma_ceiling_model_units"] = .15
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "initial seed sigma"):
                load_bundle(path)
            document["scale_bounds"] = None
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "scale_bounds"):
                load_bundle(path)

    def test_validate_only_entrypoint_enforces_explicit_scale_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, document, _, _ = fixture(root)
            document["scale_bounds"] = dict(split_sigma_ceiling_model_units=.1,
                                             max_sigma_ceiling_model_units=.4)
            path.write_text(json.dumps(document))
            command = [sys.executable, str(Path(__file__).with_name("geometry_fit.py")),
                       "--manifest", str(path), "--validate-only"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["valid"])
            document["scale_bounds"]["max_sigma_ceiling_model_units"] = .15
            path.write_text(json.dumps(document))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("initial seed sigma exceeds", result.stderr)

    def test_unprojection_closes_nonidentity_pose_and_integer_pixel_convention(self):
        # Composition of proper rotations, with no SciPy or renderer dependency.
        az, el = .42, -.31
        rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
        ry = np.array([[np.cos(el), 0, np.sin(el)], [0, 1, 0], [-np.sin(el), 0, np.cos(el)]])
        pose = np.eye(4)
        pose[:3, :3] = rz @ ry
        pose[:3, 3] = [1.2, -.7, .4]
        original_k = np.array([[310., 0, 121.3], [0, 287., 93.6], [0, 0, 1.]])
        k = camera_intrinsics(original_k, "opencv_integer")
        y, x, depth = np.array([0, 40, 180]), np.array([0, 75, 240]), np.array([1.3, 5., 11.])
        snapshots = [v.copy() for v in (y, x, depth, k, pose)]
        world = unproject_pixels(y, x, depth, k, pose)
        camera = (world - pose[:3, 3]) @ pose[:3, :3]
        np.testing.assert_allclose(camera[:, 2], depth, atol=1e-12)
        projected_original = camera @ original_k.T
        np.testing.assert_allclose(projected_original[:, :2] / projected_original[:, 2:],
                                   np.column_stack([x, y]), atol=1e-12)
        projected_half = camera @ k.T
        np.testing.assert_allclose(projected_half[:, :2] / projected_half[:, 2:],
                                   np.column_stack([x + .5, y + .5]), atol=1e-12)
        for value, original in zip((y, x, depth, k, pose), snapshots):
            np.testing.assert_array_equal(value, original)
        self.assertEqual(unproject_pixels(y[:0], x[:0], depth[:0], k, pose).shape, (0, 3))

    def test_half_integer_intrinsics_are_not_shifted_a_second_time(self):
        k = np.array([[10., 0, 3.5], [0, 12., 2.5], [0, 0, 1.]])
        world = unproject_pixels(np.array([2]), np.array([3]), np.array([4.]),
                                 camera_intrinsics(k, "half_integer"), np.eye(4))
        np.testing.assert_array_equal(world, [[0., 0., 4.]])

    def test_bundle_loads_declared_origins_and_training_only_priors(self):
        with tempfile.TemporaryDirectory(prefix="dashsplat-geometry-test-") as directory:
            root = Path(directory).resolve()
            path, document, original_seeds, original_priors = fixture(root)
            manifest, seeds, kinds, views, train, priors = load_bundle(path)
            self.assertEqual([v["id"] for v in train], ["view-0", "view-1"])
            self.assertEqual([v["split"] for v in views], ["train", "train", "holdout", "holdout"])
            self.assertEqual(manifest["origin_path"], root / "origins.npz")
            self.assertEqual(manifest["prior_path"], root / "priors.npz")
            np.testing.assert_array_equal(kinds, [0, 1])
            np.testing.assert_array_equal(seeds["means"], original_seeds["means"].astype(np.float32))
            for key in original_priors:
                np.testing.assert_array_equal(priors[key], original_priors[key])
            self.assertTrue(all(v["target"].dtype == np.float32 and v["allow"].dtype == np.bool_ for v in views))
            np.testing.assert_array_equal(views[0]["K"], document["views"][0]["K"])

    def test_prior_view_ids_cannot_be_reordered_or_include_holdouts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, _, _, priors = fixture(root)
            for ids in (["view-1", "view-0"], ["view-0", "view-2"], ["view-0", "view-0"]):
                with self.subTest(ids=ids):
                    np.savez(root / "priors.npz", **dict(priors, view_ids=np.array(ids)))
                    with self.assertRaisesRegex(ValueError, "training views exactly"):
                        load_bundle(path)

    def test_priors_reject_depth_component_mismatch_nonfinite_types_and_wrong_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, _, _, priors = fixture(root)
            mutations = [
                lambda p: p["depth"].__setitem__((0, 0, 1), 0),
                lambda p: p["component"].__setitem__((0, 0, 1), -1),
                lambda p: p["depth"].__setitem__((0, 0, 1), np.nan),
                lambda p: p["depth"].__setitem__((0, 0, 1), -1),
                lambda p: p["component"].__setitem__((0, 0, 1), 2),
                lambda p: p.update(depth=p["depth"].astype(np.int32)),
                lambda p: p.update(component=p["component"].astype(np.float32)),
                lambda p: p.update(road=p["road"].astype(np.uint8)),
                lambda p: p.update(sky=p["sky"][:, :-1]),
            ]
            for mutate in mutations:
                invalid = copy.deepcopy(priors)
                mutate(invalid)
                np.savez(root / "priors.npz", **invalid)
                with self.assertRaises(ValueError):
                    load_bundle(path)

    def test_origins_reject_invalid_kind_type_count_and_value(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, _, _, _ = fixture(root)
            for kinds in ([0], [0, 2], [-1, 1], [0., 1.], [[0, 1]]):
                np.savez(root / "origins.npz", kind=np.array(kinds))
                with self.assertRaisesRegex(ValueError, "initial kinds"):
                    load_bundle(path)

    def test_holdout_grid_mismatch_is_rejected_before_rendering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, _, _, _ = fixture(root)
            Image.fromarray(np.zeros((5, 8, 3), np.uint8)).save(root / "image2.png")
            Image.fromarray(np.full((5, 8), 255, np.uint8)).save(root / "mask2.png")
            with self.assertRaisesRegex(ValueError, "grid"):
                load_bundle(path)

    def test_prior_and_origin_paths_reject_symlink_escapes(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as other:
            root, outside = Path(directory), Path(other)
            path, document, _, _ = fixture(root)
            np.savez(outside / "outside.npz", kind=np.array([0, 1]))
            (root / "outside.npz").symlink_to(outside / "outside.npz")
            (root / "outside-parent").symlink_to(outside, target_is_directory=True)
            for field in ("seed_origins", "training_priors"):
                for asset in ("outside.npz", "outside-parent/outside.npz"):
                    path.write_text(json.dumps(dict(document, **{field: asset})))
                    with self.assertRaisesRegex(ValueError, "inside the manifest directory"):
                        load_bundle(path)


if __name__ == "__main__":
    unittest.main()
