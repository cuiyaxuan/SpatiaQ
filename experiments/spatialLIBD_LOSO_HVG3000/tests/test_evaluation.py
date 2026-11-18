import unittest

import numpy as np

from evaluation import (
    expected_calibration_error, probability_metrics, selective_prediction_rows,
    uncertainty_columns,
)


class EvaluationTest(unittest.TestCase):
    def test_perfect_probabilities(self):
        classes = ["A", "B"]
        truth = np.array(["A", "B", "A", "B"])
        probability = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
        metrics, _ = probability_metrics(truth, probability, classes, 5)
        self.assertAlmostEqual(metrics["brier"], 0.0)
        self.assertAlmostEqual(metrics["ece"], 0.0)

    def test_uncertainty_orders_confidence(self):
        probability = np.array([[0.99, 0.01], [0.5, 0.5]])
        values = uncertainty_columns(probability)
        self.assertLess(values["predictive_entropy"][0], values["predictive_entropy"][1])
        self.assertGreater(values["probability_margin"][0], values["probability_margin"][1])

    def test_selective_prediction(self):
        truth = np.array(["A", "A", "B", "B"])
        predicted = np.array(["A", "A", "A", "B"])
        confidence = np.array([0.99, 0.9, 0.1, 0.8])
        rows = selective_prediction_rows(
            truth, predicted, predicted, confidence, confidence, [1.0, 0.5], {}
        )
        classifier = [row for row in rows if row["method"] == "classifier"]
        by_coverage = {row["coverage"]: row for row in classifier}
        self.assertGreater(by_coverage[0.5]["accuracy"], by_coverage[1.0]["accuracy"])


if __name__ == "__main__":
    unittest.main()

