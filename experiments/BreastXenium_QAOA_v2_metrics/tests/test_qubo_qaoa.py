import unittest
import numpy as np

from tests import _paths  # noqa: F401
from spatiaq.qubo import knn_graph, ordinal_penalty, path_mixer, qaoa_state


class QuboQaoaTests(unittest.TestCase):
    def test_k50_is_bounded_for_small_data(self):
        graph = knn_graph(np.array([[0, 0], [1, 0], [2, 0]], float), 50)
        self.assertEqual(graph.shape, (3, 3))
        self.assertEqual(graph.nnz, 6)

    def test_ordinal_penalty_and_qaoa_normalization(self):
        classes = ["A", "B", "C"]
        weights = ordinal_penalty(classes, classes, 1, 3)
        self.assertEqual(weights[0, 1], 1)
        self.assertEqual(weights[0, 2], 3)
        costs = np.arange(9, dtype=float).reshape(3, 3)
        state = qaoa_state(np.array([0.2, 0.3]), costs, path_mixer(classes, classes))
        self.assertAlmostEqual(float(np.sum(np.abs(state) ** 2)), 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
