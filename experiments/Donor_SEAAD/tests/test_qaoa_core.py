import unittest
import numpy as np

from spatiaq.hybrid.qaoa_core import normalise, ordinal_penalty, path_mixer, qaoa_state


class QAOACoreTest(unittest.TestCase):
    def test_ordinal_penalty(self):
        classes = ["L1", "L2/3", "L4", "WM"]
        weights = ordinal_penalty(classes, classes, 3.0)
        self.assertEqual(weights[0, 0], 0)
        self.assertEqual(weights[0, 1], 1)
        self.assertEqual(weights[0, 2], 3)

    def test_state_is_normalised(self):
        classes = ["L1", "L2/3", "L4"]
        costs = normalise(np.arange(9).reshape(3, 3))
        state = qaoa_state(np.array([0.4, 0.2, -0.3, 0.1]), costs,
                           path_mixer(classes, classes))
        self.assertAlmostEqual(float(np.abs(state).sum() * 0 + np.sum(np.abs(state) ** 2)), 1.0, places=7)


if __name__ == "__main__":
    unittest.main()
