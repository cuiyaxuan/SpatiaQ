import unittest

from tests import _paths  # noqa: F401

import numpy as np
import pandas as pd

from data_pairing import align_vars, overlap_mask


class FakeAnnData:
    """Small AnnData-like object for dependency-light pairing tests."""

    def __init__(self, matrix, obs, var_names, spatial):
        self.X = np.asarray(matrix)
        self.obs = obs.copy()
        self.var_names = pd.Index(var_names)
        self.obsm = {"spatial": np.asarray(spatial, dtype=float)}

    @property
    def obs_names(self):
        return self.obs.index

    @property
    def n_obs(self):
        return len(self.obs)

    def __getitem__(self, index):
        rows, columns = index
        row_positions = np.arange(self.n_obs)[rows]
        column_positions = self.var_names.get_indexer(columns)
        if (column_positions < 0).any():
            raise KeyError("unknown variable")
        return FakeAnnData(
            self.X[np.ix_(np.atleast_1d(row_positions), column_positions)],
            self.obs.iloc[np.atleast_1d(row_positions)],
            self.var_names[column_positions],
            self.obsm["spatial"][np.atleast_1d(row_positions)],
        )

    def copy(self):
        return FakeAnnData(self.X, self.obs, self.var_names, self.obsm["spatial"])


def make_adata(names, coords, genes=("g1", "g2")):
    obs = pd.DataFrame({"celltypes": ["A"] * len(names)}, index=names)
    return FakeAnnData(np.ones((len(names), len(genes))), obs, genes, coords)


class PairingTests(unittest.TestCase):
    def test_obs_name_overlap(self):
        train = make_adata(["a", "c"], [[0, 0], [2, 2]])
        full = make_adata(["a", "b", "c", "d"], [[0, 0], [1, 1], [2, 2], [3, 3]])
        mask, meta = overlap_mask(train, full)
        np.testing.assert_array_equal(mask, [True, False, True, False])
        self.assertEqual(meta["overlap_method"], "obs_names")

    def test_auto_falls_back_to_spatial(self):
        train = make_adata(["x", "y"], [[0, 0], [2, 2]])
        full = make_adata(["a", "b", "c"], [[0, 0], [1, 1], [2, 2]])
        mask, meta = overlap_mask(train, full)
        np.testing.assert_array_equal(mask, [True, False, True])
        self.assertTrue(meta["overlap_method"].startswith("spatial_round"))

    def test_gene_reordering(self):
        train = make_adata(["a"], [[0, 0]], genes=("g1", "g2"))
        test = make_adata(["b"], [[1, 1]], genes=("g2", "g1"))
        _, aligned, mode = align_vars(train, test)
        self.assertEqual(list(aligned.var_names), ["g1", "g2"])
        self.assertEqual(mode, "reordered_full_to_train")

    def test_prad_obs_coordinate_fallback(self):
        value = make_adata(["a", "b"], [[0, 0], [1, 1]])
        del value.obsm["spatial"]
        value.obs["X_coord"] = [10.0, 20.0]
        value.obs["Y_coord"] = [30.0, 40.0]
        from data_pairing import spatial_coordinates

        np.testing.assert_array_equal(
            spatial_coordinates(value, "spatial"), [[10.0, 30.0], [20.0, 40.0]]
        )


if __name__ == "__main__":
    unittest.main()
