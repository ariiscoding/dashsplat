"""Synthetic NumPy-only lineage checks; no renderer, files or private inputs."""

import unittest

import numpy as np

from pipeline.run.gaussian_lineage import Ledger


class GaussianLineageTests(unittest.TestCase):
    def fixture(self):
        means = np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]])
        return means, Ledger(means, [0, 1, 1])

    def assert_rows_equal(self, actual, expected):
        self.assertEqual(set(actual), set(expected))
        for key in actual:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)

    def test_survivors_keep_ids_and_birth_metadata_through_permutation_and_prune(self):
        means, ledger = self.fixture()
        old = ledger.asdict()
        ledger.replace([2, 0], [2, 0], means[[2, 0]] + 1, 4)
        self.assert_rows_equal(ledger.asdict(), {key: value[[2, 0]] for key, value in old.items()})

    def test_children_inherit_root_but_get_unique_ids_parent_and_generation(self):
        means, ledger = self.fixture()
        positions = means[[1, 0, 0]] + .2
        ledger.replace([1, -1, -1], [1, 0, 0], positions, 10)
        rows = ledger.asdict()
        np.testing.assert_array_equal(rows["unique_id"], [1, 3, 4])
        np.testing.assert_array_equal(rows["root_origin"], [1, 0, 0])
        np.testing.assert_array_equal(rows["root_position"], means[[1, 0, 0]])
        np.testing.assert_array_equal(rows["parent_id"], [-1, 0, 0])
        np.testing.assert_array_equal(rows["birth_step"], [0, 10, 10])
        np.testing.assert_array_equal(rows["event"], ["initial", "densified", "densified"])
        ledger.replace([-1, 2], [1, 2], positions[[1, 2]] + .3, 20)
        rows = ledger.asdict()
        np.testing.assert_array_equal(rows["unique_id"], [5, 4])
        np.testing.assert_array_equal(rows["generation"], [2, 1])
        np.testing.assert_array_equal(rows["parent_id"], [3, 0])
        np.testing.assert_array_equal(rows["root_position"], means[[0, 0]])

    def test_parentless_seed_has_new_root_without_negative_index_wraparound(self):
        means, ledger = self.fixture()
        seed = np.array([8., 9., 10.])
        ledger.replace([2, -1], [2, -1], np.vstack([means[2], seed]), 8,
                       new_kind=[-1, 7], new_view=[-1, 12], new_pixel=[[-1, -1], [5.5, 6.5]])
        rows = ledger.asdict()
        self.assertEqual(rows["unique_id"][1], 3)
        self.assertEqual(rows["root_origin"][1], 3)
        np.testing.assert_array_equal(rows["root_position"][1], seed)
        self.assertEqual(rows["origin_kind"][1], 7)
        self.assertEqual(rows["source_view"][1], 12)
        self.assertEqual(rows["parent_id"][1], -1)
        self.assertEqual(rows["event"][1], "seeded")
        ledger.replace([-1], [1], [seed + 1], 9)
        rows = ledger.asdict()
        self.assertEqual(rows["root_origin"][0], 3)
        self.assertEqual(rows["origin_kind"][0], 7)
        self.assertEqual(rows["source_view"][0], 12)
        np.testing.assert_array_equal(rows["source_pixel"][0], [5.5, 6.5])

    def test_bad_indices_and_metadata_fail_atomically(self):
        means, ledger = self.fixture()
        original = ledger.asdict()
        cases = [
            dict(source_index=[3], parent_index=[3]),
            dict(source_index=[-2], parent_index=[0]),
            dict(source_index=[-1], parent_index=[3]),
            dict(source_index=[0.], parent_index=[0]),
            dict(source_index=[0], parent_index=[-1]),
            dict(source_index=[0], parent_index=[1]),
            dict(source_index=[-1], parent_index=[-1]),
            dict(source_index=[-1], parent_index=[-1], new_kind=[-1]),
            dict(source_index=[-1], parent_index=[-1], new_kind=[2, 3]),
            dict(source_index=[-1], parent_index=[-1], new_kind=[2], new_pixel=[[1, -1]]),
            dict(source_index=[0], parent_index=[0], new_kind=[2]),
            dict(source_index=[0], parent_index=[0], new_view=[2]),
            dict(source_index=[0], parent_index=[0], new_pixel=[[1, 2]]),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ledger.replace(new_means=means[:1], step=1, **kwargs)
            self.assert_rows_equal(ledger.asdict(), original)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ledger.replace([0, 0], [0, 0], means[:2], 1)
        for bad in (means[:, :2], [[np.nan, 0, 0]], [[True, False, True]]):
            with self.assertRaises(ValueError):
                ledger.replace([0], [0], bad, 1)
        with self.assertRaises(ValueError):
            ledger.replace([0], [0], means[:1], True)
        self.assert_rows_equal(ledger.asdict(), original)

    def test_diagnostics_measure_root_displacement_by_kind_and_exports_are_copies(self):
        means, ledger = self.fixture()
        current = means + [[3, 4, 0], [0, 0, 0], [0, 0, 2]]
        report = ledger.diagnostics(current)
        self.assertEqual(report["units"], "model_units")
        self.assertEqual(report["by_origin_kind"]["0"]["mean"], 5)
        self.assertEqual(report["by_origin_kind"]["1"]["mean"], 1)
        exported = ledger.asdict()
        self.assertTrue(all(value.dtype.kind != "O" for value in exported.values()))
        exported["root_position"][:] = 100
        means[:] = 100
        self.assertEqual(ledger.diagnostics(current), report)
        with self.assertRaises(ValueError):
            ledger.diagnostics(current[:1])

    def test_empty_prune_keeps_monotonic_ids_and_rejects_reversed_time(self):
        means, ledger = self.fixture()
        empty = np.array([], dtype=np.int64)
        ledger.replace(empty, empty, np.empty((0, 3)), 4)
        self.assertEqual(len(ledger), 0)
        self.assertEqual(ledger.diagnostics(np.empty((0, 3)))["by_origin_kind"], {})
        with self.assertRaises(ValueError):
            ledger.replace([-1], [-1], means[:1], 3, new_kind=[2])
        ledger.replace([-1], [-1], means[:1], 5, new_kind=[2])
        self.assertEqual(ledger.asdict()["unique_id"][0], 3)


if __name__ == "__main__":
    unittest.main()
