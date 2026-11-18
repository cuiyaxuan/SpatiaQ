import unittest

import torch

from spatiaq.hybrid.model import SpatialQuantumHybridModel


class ModelTest(unittest.TestCase):
    def test_forward_backward(self):
        model = SpatialQuantumHybridModel(
            input_dim=10, gene_dim=8, n_classes=4, width=16, heads=4,
            layers=1, n_cells=3, quantum_layers=2,
        )
        x = torch.randn(7, 10)
        neighbours = torch.tensor([
            [i, (i + 1) % 7, (i + 2) % 7] for i in range(7)
        ])
        output = model(x, neighbours)
        self.assertEqual(tuple(output.shape), (7, 4))
        output.sum().backward()
        self.assertIsNotNone(model.head.circuit.theta.grad)


if __name__ == "__main__":
    unittest.main()
