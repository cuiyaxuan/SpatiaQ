import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from config import Config
from visualize_spatial import save_spatial_figures


class SpatialFigureTest(unittest.TestCase):
    def test_three_png_types_are_written(self):
        obs = pd.DataFrame({
            "Section": pd.Categorical(["S1"] * 8),
            "Donor ID": pd.Categorical(["D1"] * 8),
            "Layer annotation": pd.Categorical(["L1"] * 4 + ["L2"] * 4),
            "v11_consensus_split_train10": pd.Categorical(["train"] * 2 + ["test"] * 6),
            "v11_consensus_spatial_q_hybrid_label_train10": pd.Categorical(
                ["L1"] * 3 + ["L2"] * 5
            ),
            "v11_consensus_qaoa_label_train10": pd.Categorical(["L1"] * 4 + ["L2"] * 4),
        }, index=[f"cell{i}" for i in range(8)])
        adata = ad.AnnData(np.ones((8, 2)), obs=obs)
        adata.obsm["spatial"] = np.array([[i % 4, i // 4] for i in range(8)], dtype=float)
        with tempfile.TemporaryDirectory() as directory:
            save_spatial_figures(adata, {"train10": {}}, directory, Config())
            paths = sorted(path.name for path in (Path(directory) / "train10").glob("*.png"))
            self.assertEqual(paths, [
                "S1__classified.png", "S1__original.png", "S1__train_test.png"
            ])


if __name__ == "__main__":
    unittest.main()
