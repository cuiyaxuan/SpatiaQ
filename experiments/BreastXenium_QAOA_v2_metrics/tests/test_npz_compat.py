import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests import _paths  # noqa: F401
from step2_select_lambda import load_run
from step3_qaoa import load_item


class NpzCompatibilityTests(unittest.TestCase):
    def test_old_object_string_arrays_are_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Replicate1" / "seed42"
            path.mkdir(parents=True)
            np.savez_compressed(
                path / "classifier_output.npz",
                cells=np.array(["a", "b"], dtype=object),
                truth=np.array(["A", "B"], dtype=object),
                classes=np.array(["A", "B"], dtype=object),
            )
            self.assertEqual(load_run(directory, "Replicate1", 42)["truth"].tolist(), ["A", "B"])
            self.assertEqual(load_item(directory, "Replicate1", 42)["cells"].tolist(), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
