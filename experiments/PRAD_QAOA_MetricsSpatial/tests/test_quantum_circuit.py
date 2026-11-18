"""NumPy checks of the neighbourhood circuit definition (no PyTorch / Qiskit needed)."""

import unittest

import numpy as np

from tests import _paths  # noqa: F401


class NeighbourhoodCircuitTest(unittest.TestCase):
    def test_definition(self):
        from spatiaq.quantum_circuit import (NeighborhoodConfig, describe_neighborhood, neighborhood_edges,
                                     neighborhood_observables, neighborhood_ops)

        cfg = NeighborhoodConfig(9, 3, "star")
        self.assertEqual(neighborhood_edges(cfg), [(0, j) for j in range(1, 9)])
        self.assertEqual(len(neighborhood_observables(cfg)), 1 + 2 * 8)
        info = describe_neighborhood(cfg)
        self.assertEqual(info["n_two_qubit_gates"], 8 * 2)
        self.assertEqual(sum(op[0] == "rzz" for op in neighborhood_ops(cfg)), 16)

    def test_reference_simulator(self):
        from spatiaq.quantum_circuit import NeighborhoodConfig, numpy_neighborhood_features

        cfg = NeighborhoodConfig(4, 2, "star")
        rng = np.random.default_rng(0)
        x = rng.uniform(-np.pi, np.pi, (4, 2, 2))
        theta = np.zeros((2, 2, 3))
        features = numpy_neighborhood_features(cfg, x, theta, np.zeros((2, 3)))
        self.assertEqual(features.shape, (1 + 2 * 3,))
        self.assertTrue(np.all(np.abs(features) <= 1 + 1e-12))
        # all rotations zero -> |0...0>, every Z string = +1
        np.testing.assert_allclose(numpy_neighborhood_features(cfg, np.zeros_like(x), theta, np.zeros((2, 3))),
                                   np.ones(7), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
