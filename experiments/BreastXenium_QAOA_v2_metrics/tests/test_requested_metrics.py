import unittest

import numpy as np

from tests import _paths  # noqa: F401
from step3_qaoa import REQUESTED_METRICS, requested_metrics


class RequestedMetricTests(unittest.TestCase):
    def test_exact_column_names_and_perfect_values(self):
        truth = np.array(["A", "B", "A", "B"])
        probability = np.array([[.9, .1], [.1, .9], [.8, .2], [.2, .8]])
        values = requested_metrics(truth, truth.copy(), probability, ["A", "B"], "test_final")
        expected = {f"test_final_{metric}" for metric in REQUESTED_METRICS}
        self.assertEqual(set(values), expected)
        for key in expected:
            self.assertAlmostEqual(values[key], 1.0)


if __name__ == "__main__":
    unittest.main()
