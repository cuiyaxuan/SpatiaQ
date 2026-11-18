import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch is not installed")
class ModelTest(unittest.TestCase):
    def test_forward_and_backward(self):
        from spatiaq.hybrid.model import SpatialQuantumHybridModel
        model = SpatialQuantumHybridModel(
            input_dim=7, gene_dim=5, n_classes=4, width=16, heads=4,
            layers=1, n_cells=3, quantum_layers=2,
        )
        x = torch.randn(6, 7)
        neighbours = torch.tensor([[i, (i + 1) % 6, (i + 2) % 6] for i in range(6)])
        output = model(x, neighbours)
        self.assertEqual(tuple(output.shape), (6, 4))
        output.sum().backward()
        self.assertIsNotNone(model.head.circuit.theta.grad)


if __name__ == "__main__":
    unittest.main()
