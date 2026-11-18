import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from data import (
    ROLE_KEY, all_folds, assign_calibration_roles, clean_labels,
    load_donor_map, match_diag_to_full, select_hvg,
)


class DataTest(unittest.TestCase):
    def test_clean_labels(self):
        result = clean_labels(["Layer_1", np.nan, " nan ", "WM", "unknown"])
        self.assertEqual(result[0], "Layer_1")
        self.assertIsNone(result[1])
        self.assertIsNone(result[2])
        self.assertEqual(result[3], "WM")
        self.assertIsNone(result[4])

    def test_coordinate_fallback(self):
        full = ad.AnnData(np.zeros((3, 2)))
        diag = ad.AnnData(np.zeros((2, 2)))
        full.obs_names = ["a", "b", "c"]
        diag.obs_names = ["x", "y"]
        full.obsm["spatial"] = np.array([[0, 0], [1, 1], [2, 2]])
        diag.obsm["spatial"] = np.array([[2, 2], [0, 0]])
        index, method = match_diag_to_full(full, diag)
        np.testing.assert_array_equal(index, [2, 0])
        self.assertEqual(method, "spatial")

    def test_stratified_calibration_keeps_fit_example(self):
        value = ad.AnnData(np.zeros((12, 2)))
        value.obs["ground_truth"] = pd.Categorical(
            ["A"] * 3 + ["B"] * 3 + ["A"] * 3 + ["B"] * 3
        )
        value.obs["Section"] = pd.Categorical(["s1"] * 6 + ["s2"] * 6)
        role = assign_calibration_roles(value, "ground_truth", "Section", 0.2, 42, 0)
        for section in ("s1", "s2"):
            for label in ("A", "B"):
                mask = (value.obs["Section"].astype(str) == section) & (
                    value.obs["ground_truth"].astype(str) == label
                )
                self.assertTrue(np.any(role[mask] == "fit"))
                self.assertTrue(np.any(role[mask] == "calibration"))
        self.assertIn(ROLE_KEY, value.obs)

    def test_hvg_returns_requested_count(self):
        matrix = sparse.csr_matrix(np.arange(100, dtype=float).reshape(10, 10))
        value = ad.AnnData(matrix)
        selected = select_hvg(value, np.ones(10, dtype=bool), 3)
        self.assertEqual(len(selected), 3)
        self.assertTrue(np.all(np.diff(selected) >= 0))

    def test_twelve_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.json"
            path.write_text(
                '{"d1":["1","2","3","4"],"d2":["5","6","7","8"],'
                '"d3":["9","10","11","12"]}'
            )
            folds = all_folds(load_donor_map(path))
            self.assertEqual(len(folds), 12)
            self.assertTrue(all(len(item["train_sections"]) == 3 for item in folds))


if __name__ == "__main__":
    unittest.main()

