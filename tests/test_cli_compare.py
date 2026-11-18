import tempfile
import unittest
from pathlib import Path

import pandas as pd

from spatiaq.cli import main


class CompareTest(unittest.TestCase):
    def _tree(self, root, value):
        (root / "qaoa" / "seed42").mkdir(parents=True)
        pd.DataFrame({"metric": ["ARI", "F1"], "value": [0.5, value]}).to_csv(
            root / "qaoa" / "seed42" / "metrics.csv", index=False)

    def test_identical_and_different(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = Path(tmp, "a"), Path(tmp, "b"), Path(tmp, "c")
            self._tree(a, 0.75), self._tree(b, 0.75), self._tree(c, 0.70)
            self.assertEqual(main(["compare", str(a), str(b)]), 0)
            self.assertEqual(main(["compare", str(a), str(c)]), 1)
            self.assertEqual(main(["compare", str(a), str(c), "--atol", "0.1"]), 0)


if __name__ == "__main__":
    unittest.main()
