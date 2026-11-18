import unittest
import numpy as np

from donor_split import donor_relative_split


class DonorSplitTest(unittest.TestCase):
    def test_rare_layer_pools_across_sections(self):
        items = [
            {"section": "A", "coords": np.array([[0, 0], [1, 0], [0, 1]]),
             "labels": np.array(["L2/3", "L2/3", "L1"], dtype=object)},
            {"section": "B", "coords": np.array([[0, 0], [1, 0], [1, 1]]),
             "labels": np.array(["L2/3", "L2/3", "L1"], dtype=object)},
        ]
        split, metadata = donor_relative_split(items, 0.5)
        self.assertEqual(sum(x["train"].sum() for x in split.values()), 3)
        self.assertEqual(sum(x["test"].sum() for x in split.values()), 3)
        self.assertEqual(metadata["split_unit"], "donor")


if __name__ == "__main__":
    unittest.main()
