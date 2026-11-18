import unittest

import numpy as np

from spatiaq.hybrid.qaoa_core import normalise, ordinal_penalty, path_mixer, qaoa_state


class QAOATest(unittest.TestCase):
    def test_layer_penalty(self):
        classes = ["Layer_1", "Layer_2", "Layer_3", "WM"]
        weights = ordinal_penalty(classes, classes, 3.0)
        self.assertEqual(weights[0, 0], 0)
        self.assertEqual(weights[0, 1], 1)
        self.assertEqual(weights[0, 2], 3)

    def test_state_is_normalised(self):
        classes = ["Layer_1", "Layer_2", "Layer_3"]
        costs = normalise(np.arange(9).reshape(3, 3))
        state = qaoa_state(
            np.array([0.4, 0.2, -0.3, 0.1]), costs,
            path_mixer(classes, classes),
        )
        self.assertAlmostEqual(float(np.sum(np.abs(state) ** 2)), 1.0, places=7)


if __name__ == "__main__":
    unittest.main()
