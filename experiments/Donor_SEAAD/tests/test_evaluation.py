import unittest

import numpy as np

from evaluation import METRIC_NAMES, comparison_metrics


class EvaluationTest(unittest.TestCase):
    def test_exact_metric_schema_and_perfect_scores(self):
        truth = np.array(["L1", "L1", "L2", "L2"], dtype=object)
        scores = np.array([
            [0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]
        ])
        result = comparison_metrics(truth, truth, truth, ["L1", "L2"], scores)
        expected = {"n_test"}
        expected.update(f"test_final_{name}" for name in METRIC_NAMES)
        expected.update(f"test_refined_{name}" for name in METRIC_NAMES)
        self.assertEqual(set(result), expected)
        for key, value in result.items():
            if key != "n_test":
                self.assertAlmostEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
