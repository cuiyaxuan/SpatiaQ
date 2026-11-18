"""v10 ordinal QUBO + QAOA (spatiaq.qubo / qaoa_solver) and v11 core (spatiaq.hybrid.qaoa_core)."""
import unittest

import numpy as np


def toy_problem(n=90, seed=0):
    from spatiaq.qubo import knn_graph, ordinal_penalty

    rng = np.random.default_rng(seed)
    classes = ["A", "B", "C"]
    coordinates = rng.uniform(0, 10, (n, 2))
    truth = np.minimum((coordinates[:, 1] // 3.4).astype(int), 2)
    probabilities = rng.dirichlet(np.ones(3), n) * 0.5
    probabilities[np.arange(n), truth] += 0.5
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return classes, -np.log(probabilities), knn_graph(coordinates, 8), ordinal_penalty(classes, classes, 1.0, 3.0), truth


class V10Test(unittest.TestCase):
    def test_patch_cost_matches_global_energy_delta(self):
        from spatiaq.qubo import energy, patch_costs

        _, unary, graph, weights, _ = toy_problem()
        labels = unary.argmin(axis=1)
        cells = [0, int(graph.indices[graph.indptr[0]])]
        costs = patch_costs(cells, unary, graph, weights, 0.5, labels)
        changed = labels.copy()
        changed[cells] = [(labels[cells[0]] + 1) % 3, (labels[cells[1]] + 2) % 3]
        local = costs[tuple(changed[cells])] - costs[tuple(labels[cells])]
        total = energy(unary, graph, weights, 0.5, changed) - energy(unary, graph, weights, 0.5, labels)
        self.assertAlmostEqual(local, total, places=9)

    def test_qaoa_state_is_normalized(self):
        from spatiaq.qubo import path_mixer, qaoa_state

        costs = np.arange(27, dtype=float).reshape(3, 3, 3)
        state = qaoa_state([0.2, 0.3, 0.4, -0.2], costs, path_mixer(["A", "B", "C"], ["A", "B", "C"]))
        self.assertAlmostEqual(float(np.sum(np.abs(state) ** 2)), 1.0, places=10)

    def test_annealing_and_qaoa_descent_never_raise_energy(self):
        from spatiaq.qaoa_solver import partition
        from spatiaq.qubo import anneal, energy

        _, unary, graph, weights, truth = toy_problem()
        start = unary.argmin(axis=1)
        smoothed = anneal(unary, graph, weights, 0.5, sweeps=10, seed=0)
        self.assertLessEqual(energy(unary, graph, weights, 0.5, smoothed),
                             energy(unary, graph, weights, 0.5, start) + 1e-9)
        blocks = partition(graph, 3, np.random.default_rng(0))
        covered = np.sort(np.concatenate([np.asarray(b) for b in blocks]))
        np.testing.assert_array_equal(covered, np.arange(len(truth)))


class V11Test(unittest.TestCase):
    def test_layer_penalty(self):
        from spatiaq.hybrid.qaoa_core import ordinal_penalty

        classes = ["Layer_1", "Layer_2", "Layer_3", "WM"]
        weights = ordinal_penalty(classes, classes, 3.0)
        self.assertEqual((weights[0, 0], weights[0, 1], weights[0, 2]), (0, 1, 3))

    def test_state_is_normalised(self):
        from spatiaq.hybrid.qaoa_core import normalise, path_mixer, qaoa_state

        classes = ["Layer_1", "Layer_2", "Layer_3"]
        state = qaoa_state(np.array([0.4, 0.2, -0.3, 0.1]), normalise(np.arange(9).reshape(3, 3)),
                           path_mixer(classes, classes))
        self.assertAlmostEqual(float(np.sum(np.abs(state) ** 2)), 1.0, places=7)


if __name__ == "__main__":
    unittest.main()
