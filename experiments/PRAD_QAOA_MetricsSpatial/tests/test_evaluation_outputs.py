import unittest

import numpy as np

from tests import _paths  # noqa: F401
from evaluation_outputs import METRIC_NAMES, comparison_row, metric_bundle


class EvaluationOutputTests(unittest.TestCase):
    def test_perfect_prediction_metrics_and_exact_columns(self):
        truth = np.asarray(["A", "A", "B", "B", "C", "C"])
        classes = ["A", "B", "C"]
        probability = np.full((len(truth), len(classes)), 0.05)
        indices = {label: index for index, label in enumerate(classes)}
        for row, label in enumerate(truth):
            probability[row, indices[label]] = 0.9
        values = metric_bundle(truth, truth, probability, classes)
        self.assertEqual(tuple(values), METRIC_NAMES)
        for key in METRIC_NAMES:
            self.assertAlmostEqual(values[key], 1.0, places=10)

        row = comparison_row(
            "mid30", "celltypes", 42, "evaluation", truth,
            truth, probability, truth, probability, classes,
        )
        expected = {
            *(f"test_final_{name}" for name in METRIC_NAMES),
            *(f"test_refined_{name}" for name in METRIC_NAMES),
        }
        self.assertTrue(expected.issubset(row))
        self.assertEqual(len(expected), 24)

    def test_unseen_truth_is_kept_in_hard_metrics(self):
        truth = np.asarray(["A", "B", "unseen"])
        prediction = np.asarray(["A", "B", "A"])
        probability = np.asarray([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2]])
        values = metric_bundle(truth, prediction, probability, ["A", "B"])
        self.assertAlmostEqual(values["Accuracy"], 2 / 3)
        self.assertTrue(np.isfinite(values["PR-AUC"]))


if __name__ == "__main__":
    unittest.main()
