"""Core checks for the v10 ordinal-QUBO and QAOA code used by PRAD."""

import unittest

import numpy as np

from tests import _paths  # noqa: F401

try:
    import scipy  # noqa: F401
except ImportError:  # local lightweight runtime; server requirements include scipy
    scipy = None


def toy_problem(n=90, seed=0):
    from spatiaq.qubo import knn_graph, ordinal_penalty

    rng = np.random.default_rng(seed)
    classes = ["A", "B", "C"]
    coordinates = rng.uniform(0, 10, (n, 2))
    truth = np.minimum((coordinates[:, 1] // 3.4).astype(int), 2)
    probabilities = rng.dirichlet(np.ones(3), n) * 0.5
    probabilities[np.arange(n), truth] += 0.5
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return (
        classes, -np.log(probabilities), knn_graph(coordinates, 8),
        ordinal_penalty(classes, classes, 1.0, 3.0), truth,
    )


class QuboQaoaTests(unittest.TestCase):
    @unittest.skipIf(scipy is None, "scipy is not installed in the lightweight local runtime")
    def test_patch_cost_matches_global_energy_delta(self):
        from spatiaq.qubo import energy, patch_costs

        _, unary, graph, weights, _ = toy_problem()
        labels = unary.argmin(axis=1)
        cells = [0, int(graph.indices[graph.indptr[0]])]
        costs = patch_costs(cells, unary, graph, weights, 0.5, labels)
        changed = labels.copy()
        changed[cells] = [(labels[cells[0]] + 1) % 3, (labels[cells[1]] + 2) % 3]
        local_delta = costs[tuple(changed[cells])] - costs[tuple(labels[cells])]
        global_delta = energy(unary, graph, weights, 0.5, changed) - energy(
            unary, graph, weights, 0.5, labels
        )
        self.assertAlmostEqual(local_delta, global_delta, places=9)

    def test_qaoa_state_is_normalized(self):
        from spatiaq.qubo import path_mixer, qaoa_state

        costs = np.arange(27, dtype=float).reshape(3, 3, 3)
        state = qaoa_state([0.2, 0.3, 0.4, -0.2], costs, path_mixer(["A", "B", "C"], ["A", "B", "C"]))
        self.assertAlmostEqual(float(np.sum(np.abs(state) ** 2)), 1.0, places=10)

    def test_calibration_split_never_consumes_every_class(self):
        from prad_io import calibration_mask

        truth = np.asarray(["A"] * 10 + ["B"] * 5 + ["C"])
        selected = calibration_mask(truth, seed=42, fraction=0.2)
        self.assertTrue(selected.any())
        self.assertTrue((~selected).any())
        for label in set(truth):
            self.assertTrue(np.any((truth == label) & ~selected))


if __name__ == "__main__":
    unittest.main()
