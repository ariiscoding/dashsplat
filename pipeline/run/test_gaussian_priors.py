"""Synthetic checks for training-view seed support and exclusion boundaries."""

import unittest

import numpy as np

from pipeline.run.gaussian_priors import select_seed_pixels


def fixture():
    shape = (3, 4)
    return dict(pred=np.zeros((*shape, 3), np.float32), target=np.ones((*shape, 3), np.float32),
                alpha=np.zeros(shape, np.float32), allow=np.ones(shape, bool),
                depth=np.full(shape, 5., np.float32), component=np.zeros(shape, np.int8),
                road=np.zeros(shape, bool), sky=np.zeros(shape, bool))


class GaussianPriorTests(unittest.TestCase):
    def select(self, data, **kwargs):
        options = dict(max_count=100, rng=np.random.default_rng(9), near=.25, fallback_depth=0)
        options.update(kwargs)
        return select_seed_pixels(**data, **options)

    def test_supported_road_is_allowed_but_unknown_road_never_borrows_depth(self):
        data = fixture()
        data['road'][:] = True
        data['component'][0, 0] = 1
        data['depth'][1, 1] = 0
        data['component'][1, 1] = -1
        y, x, z, kind = self.select(data, fallback_depth=40.)
        self.assertEqual(len(y), 11)
        self.assertNotIn((1, 1), set(zip(y, x)))
        self.assertIn((0, 0), set(zip(y, x)))
        np.testing.assert_array_equal(z, 5.)
        np.testing.assert_array_equal(kind, 2)

    def test_inferred_seeds_are_explicit_nonroad_and_nonsky_only(self):
        data = fixture()
        data['depth'][:] = 0
        data['component'][:] = -1
        data['road'][0, :] = True
        data['sky'][1, :] = True
        self.assertEqual(len(self.select(data)[0]), 0)
        y, x, z, kind = self.select(data, fallback_depth=12.)
        np.testing.assert_array_equal(y, 2)
        np.testing.assert_array_equal(x, np.arange(4))
        np.testing.assert_array_equal(z, 12.)
        np.testing.assert_array_equal(kind, 3)

    def test_masks_coverage_and_residual_reject_candidates_independently(self):
        data = fixture()
        data['allow'][0, 0] = False
        data['sky'][0, 1] = True
        data['alpha'][0, 2] = .5
        data['target'][0, 3] = .05
        data['depth'][1, 0] = .2  # Positive near-invalid depth must not use fallback.
        data['component'][1, 1] = -1  # No declared composite support.
        y, x, _, kind = self.select(data, fallback_depth=50.)
        self.assertEqual(set(zip(y, x)), {(1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3)})
        np.testing.assert_array_equal(kind, 2)

    def test_selection_cap_is_reproducible_unique_and_can_be_zero(self):
        data = fixture()
        a, b = self.select(data, max_count=5), self.select(data, max_count=5)
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(len(set(zip(a[0], a[1]))), 5)
        self.assertTrue(all(len(array) == 0 for array in self.select(data, max_count=0)))

    def test_invalid_shapes_types_and_nonfinite_values_fail(self):
        for key, replacement in [('allow', np.ones((3, 4), np.uint8)),
                                 ('depth', np.full((3, 4), np.nan)),
                                 ('component', np.full((3, 4), 7)),
                                 ('alpha', np.zeros((4, 3))),
                                 ('target', np.full((3, 4, 3), 1.1))]:
            with self.subTest(key=key):
                data = fixture()
                data[key] = replacement
                with self.assertRaises(ValueError):
                    self.select(data)

    def test_invalid_selection_settings_fail(self):
        for options in [dict(near=0), dict(near=np.nan), dict(fallback_depth=.1),
                        dict(fallback_depth=np.inf), dict(max_count=-1),
                        dict(max_count=True), dict(rng=3)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.select(fixture(), **options)


if __name__ == '__main__':
    unittest.main()
