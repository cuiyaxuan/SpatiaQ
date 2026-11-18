"""NumPy checks of the QUBO / QAOA smoothing (no PyTorch needed)."""

import unittest

import numpy as np
import pandas as pd

from tests import _paths  # noqa: F401


def toy_problem(n=300, seed=0):
    from spatiaq.qubo import knn_graph, ordinal_penalty

    rng = np.random.default_rng(seed)
    layers = ["L1", "L2/3", "L4", "L5", "L6", "WM"]
    coords = rng.uniform(0, 20, (n, 2))
    truth = np.minimum((coords[:, 1] // 3.5).astype(int), 5)
    p = rng.dirichlet(np.ones(6) * 0.5, n) * 0.7
    p[np.arange(n), truth] += 0.3
    p /= p.sum(1, keepdims=True)
    return layers, -np.log(p), knn_graph(coords, 6), ordinal_penalty(layers, layers, 1.0, 3.0), truth


class Section:
    def __init__(self, seed):
        from spatiaq.qubo import anneal, path_mixer

        self.classes, self.unary, self.graph, self.weights, self.truth = toy_problem(seed=seed)
        self.key, self.lam = tuple(self.classes), 1.0
        self.mixer = path_mixer(self.classes, self.classes)
        self.start = self.unary.argmin(axis=1)
        self.late = anneal(self.unary, self.graph, self.weights, 1.0, sweeps=6, seed=seed)

    def blocks(self, size, count, rng):
        from spatiaq.qubo import choose_patches, patch_costs

        return [patch_costs(c, self.unary, self.graph, self.weights, self.lam, ctx)
                for ctx in (self.start, self.late) for c in choose_patches(self.graph, ctx, size, count, rng)]


class SmoothingTest(unittest.TestCase):
    def test_block_costs_match_energy(self):
        from spatiaq.qubo import energy, patch_costs

        _, unary, graph, weights, _ = toy_problem()
        labels = unary.argmin(1)
        cells = [0, int(graph.indices[graph.indptr[0]])]
        costs = patch_costs(cells, unary, graph, weights, 1.0, labels)
        other = labels.copy()
        other[cells] = [(labels[cells[0]] + 1) % 6, (labels[cells[1]] + 2) % 6]
        self.assertAlmostEqual(costs[tuple(other[cells])] - costs[tuple(labels[cells])],
                               energy(unary, graph, weights, 1.0, other) - energy(unary, graph, weights, 1.0, labels),
                               places=9)

    def test_angles_and_qaoa_descent(self):
        from spatiaq.qaoa_solver import partition, qaoa_descent, train_angles
        from spatiaq.qubo import energy

        sections = {s: Section(s) for s in range(3)}
        items = [{"section": s, "classes": list(sections[s].classes)} for s in range(3)]
        rng = np.random.default_rng(0)
        angles, log = train_angles(items, lambda it: sections[it["section"]], 2, 2, 16, rng,
                                   angle_sections=3, val_sections=1, blocks_per_section=4)
        self.assertEqual(set(angles), {1, 2})
        self.assertTrue(all(abs(b) <= np.pi / 2 + 1e-9 for b in angles[2][1::2]))
        data = sections[2]
        blocks = partition(data.graph, 2, rng)
        self.assertEqual(sorted(c for b in blocks for c in b), list(range(len(data.start))))
        final, hit, sizes = qaoa_descent(data.start, blocks, data, angles, 2, 16, rng)
        self.assertLess(energy(data.unary, data.graph, data.weights, 1.0, final),
                        energy(data.unary, data.graph, data.weights, 1.0, data.start))
        self.assertGreater(hit, 0.5)
        self.assertGreater(np.mean(final == data.truth), np.mean(data.start == data.truth))

    def test_probabilities(self):
        from spatiaq.qaoa_solver import partition, qaoa_marginals, smoothed_probabilities
        from spatiaq.qubo import energy

        data = Section(3)
        classifier = np.exp(-data.unary)
        classifier /= classifier.sum(1, keepdims=True)
        lam = data.lam
        data.lam = 0.0  # no smoothing -> classifier probabilities
        np.testing.assert_allclose(smoothed_probabilities(data, data.late), classifier, atol=1e-5)
        data.lam = lam
        prob = smoothed_probabilities(data, data.late)
        np.testing.assert_allclose(prob.sum(1), 1.0, atol=1e-5)
        # single-cell flip: probability ratio = exp(-energy difference)
        cell, other = 7, (data.late[7] + 1) % 6
        flipped = data.late.copy()
        flipped[cell] = other
        delta = energy(data.unary, data.graph, data.weights, lam, flipped) - \
            energy(data.unary, data.graph, data.weights, lam, data.late)
        self.assertAlmostEqual(np.log(prob[cell, other] / prob[cell, data.late[cell]]), -delta, places=4)
        rng = np.random.default_rng(0)
        angles = {1: np.array([0.4, 0.3]), 2: np.array([0.4, 0.3])}
        marginals = qaoa_marginals(data, data.late, partition(data.graph, 2, rng), angles)
        np.testing.assert_allclose(marginals.sum(1), 1.0, atol=1e-5)
        self.assertTrue((marginals >= 0).all())

    def test_temperature_calibration(self):
        from step4_export_h5ad import choose_temperatures

        rng = np.random.default_rng(1)
        entries, donor_of = [], {}
        for k in range(4):  # over-confident posterior: 25 % wrong with log-odds 40
            n = 500
            target = rng.integers(0, 6, n)
            pred = np.where(rng.random(n) < 0.75, target, (target + 1) % 6)
            logp = -40.0 * (np.arange(6)[None, :] != pred[:, None])
            entries.append({"seed": 42, "fraction": 0.3, "section": f"S{k}", "logp": logp,
                            "test": np.ones(n, dtype=bool), "target": target})
            donor_of[(42, 0.3, f"S{k}")] = f"D{k % 2}"
        # a Section with only 5 layers must not break the pooling
        n = 300
        target = rng.integers(0, 5, n)
        logp = -40.0 * (np.arange(5)[None, :] != target[:, None])
        entries.append({"seed": 42, "fraction": 0.3, "section": "S5layers", "logp": logp,
                        "test": np.ones(n, dtype=bool), "target": target})
        donor_of[(42, 0.3, "S5layers")] = "D0"
        chosen, table = choose_temperatures(entries, donor_of)
        self.assertEqual(len(table), 2)
        self.assertTrue(all(t >= 10 for t in chosen.values()))
        self.assertTrue((table["tune_log_loss"] < table["tune_log_loss_T1"]).all())

    def test_numeric_cell_ids(self):
        import tempfile
        from pathlib import Path
        from spatiaq.predictions_io import read_qaoa_labels

        cells = np.array(["1019171907102340387", "0042", "17"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv.gz"
            pd.DataFrame({"cell": cells, "qaoa": ["L1", "L2/3", "WM"]}).to_csv(path, index=False)
            labels = read_qaoa_labels(path, cells[::-1])
            self.assertEqual(list(labels), ["WM", "L2/3", "L1"])
            with self.assertRaises(ValueError):
                read_qaoa_labels(path, ["missing"])

    def test_cross_donor_selection(self):
        from step2_select_lambda import select

        rows = []
        for donor, best in (("A", "lam1_w23"), ("B", "lam4_w23")):
            for setting, lam in (("lam1_w23", 1.0), ("lam4_w23", 4.0)):
                rows.append({"train_fraction": 0.3, "Section": f"S{donor}", "donor": donor, "setting": setting,
                             "lam": lam, "w2": 3.0, "n_test": 100, "n_correct": 90 if setting == best else 80})
        table = select(pd.DataFrame(rows), 50).set_index("Section")
        self.assertEqual(table.loc["SA", "selected"], "lam4_w23")  # chosen on the other donor
        self.assertEqual(table.loc["SB", "selected"], "lam1_w23")
        self.assertAlmostEqual(table.loc["SA", "lam_eff"], 4 * 8 / 50)


if __name__ == "__main__":
    unittest.main()
