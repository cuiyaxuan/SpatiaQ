import unittest

from tests import _paths  # noqa: F401

try:
    import numpy as np
    import pandas as pd
    import anndata as ad
except ImportError:  # pragma: no cover - permits source checks outside the server env
    np = None
    pd = None
    ad = None

if ad is not None:
    from data_pairing import align_vars, overlap_mask


def make_adata(names, coords, genes=("g1", "g2")):
    obs = pd.DataFrame({"Annotation": ["A"] * len(names)}, index=names)
    value = ad.AnnData(np.ones((len(names), len(genes))), obs=obs)
    value.var_names = list(genes)
    value.obsm["spatial"] = np.asarray(coords, dtype=float)
    return value


@unittest.skipIf(ad is None, "anndata is not installed")
class PairingTests(unittest.TestCase):
    def test_obs_name_overlap(self):
        diag = make_adata(["a", "c"], [[0, 0], [2, 2]])
        full = make_adata(["a", "b", "c", "d"], [[0, 0], [1, 1], [2, 2], [3, 3]])
        mask, meta = overlap_mask(diag, full)
        np.testing.assert_array_equal(mask, [True, False, True, False])
        self.assertEqual(meta["overlap_method"], "obs_names")

    def test_auto_falls_back_to_spatial(self):
        diag = make_adata(["x", "y"], [[0, 0], [2, 2]])
        full = make_adata(["a", "b", "c"], [[0, 0], [1, 1], [2, 2]])
        mask, meta = overlap_mask(diag, full)
        np.testing.assert_array_equal(mask, [True, False, True])
        self.assertTrue(meta["overlap_method"].startswith("spatial_round"))

    def test_gene_reordering(self):
        diag = make_adata(["a"], [[0, 0]], genes=("g1", "g2"))
        test = make_adata(["b"], [[1, 1]], genes=("g2", "g1"))
        _, aligned, mode = align_vars(diag, test)
        self.assertEqual(list(aligned.var_names), ["g1", "g2"])
        self.assertEqual(mode, "reordered_full_to_diag20")


if __name__ == "__main__":
    unittest.main()
