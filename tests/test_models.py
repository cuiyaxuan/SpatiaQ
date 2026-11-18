"""PyTorch checks of both model generations (skipped when torch is unavailable)."""
import math
import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch is not installed")
class V10ModelTest(unittest.TestCase):
    def test_neighborhood_circuit_matches_numpy(self):
        from spatiaq.models import NeighborhoodCircuit
        from spatiaq.quantum_circuit import numpy_neighborhood_features

        torch.manual_seed(0)
        circuit = NeighborhoodCircuit(5, 3, "star", theta_init=math.pi, seed=3)
        angles = (torch.rand(4, 5, 3, 2) * 2 - 1) * math.pi
        edge = torch.rand(4, 3, len(circuit.edges)) * math.pi
        got = circuit(angles, edge).detach().double().numpy()
        theta = circuit.theta.detach().double().numpy()
        for b in range(4):
            expected = numpy_neighborhood_features(circuit.spec, angles[b].double().numpy(), theta,
                                                   edge[b].double().numpy())
            np.testing.assert_allclose(got[b], expected, atol=2e-5)

    def test_only_spatial_head_exists(self):
        from spatiaq.models import MultiClassHead

        with self.assertRaises(ValueError):
            MultiClassHead(16, 3, "linear")


@unittest.skipIf(torch is None, "torch is not installed")
class V11ModelTest(unittest.TestCase):
    def test_forward_backward(self):
        from spatiaq.hybrid.model import SpatialQuantumHybridModel

        torch.manual_seed(0)
        model = SpatialQuantumHybridModel(input_dim=10, gene_dim=8, n_classes=4, width=16, heads=4,
                                          layers=1, n_cells=3, quantum_layers=2)
        x = torch.randn(7, 10)
        neighbours = torch.tensor([[i, (i + 1) % 7, (i + 2) % 7] for i in range(7)])
        output = model(x, neighbours)
        self.assertEqual(tuple(output.shape), (7, 4))
        output.sum().backward()
        self.assertIsNotNone(model.head.circuit.theta.grad)


if __name__ == "__main__":
    unittest.main()
