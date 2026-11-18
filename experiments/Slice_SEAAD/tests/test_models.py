"""PyTorch checks of the spatial_q_hybrid model: circuit exactness, forward/backward,
optimizer groups, trainability of the circuit and exact chunked gradients."""

import math
import unittest

import numpy as np

from tests import _paths  # noqa: F401

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def small_config(**kwargs):
    from config import ExperimentConfig

    values = dict(d_model=16, n_heads=2, n_layers=1, classifier_head="spatial_q_hybrid", k_neighbors=4,
                  spatial_layers=2, walk_type="quantum_inspired")
    values.update(kwargs)
    return ExperimentConfig(**values)


@unittest.skipIf(torch is None, "torch is not installed")
class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_neighborhood_circuit_matches_numpy(self):
        from spatiaq.models import NeighborhoodCircuit
        from spatiaq.quantum_circuit import numpy_neighborhood_features

        circuit = NeighborhoodCircuit(5, 3, "star", theta_init=math.pi, seed=3)
        angles = (torch.rand(4, 5, 3, 2) * 2 - 1) * math.pi
        edge = torch.rand(4, 3, len(circuit.edges)) * math.pi
        got = circuit(angles, edge).detach().double().numpy()
        theta = circuit.theta.detach().double().numpy()
        for b in range(4):
            expected = numpy_neighborhood_features(circuit.spec, angles[b].double().numpy(), theta,
                                                   edge[b].double().numpy())
            np.testing.assert_allclose(got[b], expected, atol=2e-5)

    def test_model_forward_backward_and_groups(self):
        from main import build_model, build_optimizer

        x = torch.randn(30, 8)
        neighbors = torch.randint(0, 30, (30, 5))
        neighbors[:, 0] = torch.arange(30)
        cfg = small_config()
        encoder, classifier = build_model(8, 6, 3, cfg, torch.device("cpu"))
        self.assertTrue(encoder.expose_tokens)
        tokens = encoder(x, neighbors)
        self.assertEqual(tuple(tokens.shape), (30, 5, 18))
        logits = classifier(tokens)
        self.assertEqual(tuple(logits.shape), (30, 3))
        self.assertEqual(tuple(encoder.decode_gene(tokens).shape), (30, 6))
        optimizer = build_optimizer(encoder, classifier, cfg)
        names = {g["name"]: g for g in optimizer.param_groups}
        self.assertEqual(len(names["gates"]["params"]), 2)    # walk gate + hybrid gate
        self.assertEqual(len(names["circuit"]["params"]), 1)  # circuit theta
        seen = [id(p) for g in optimizer.param_groups for p in g["params"]]
        every = {id(p) for p in list(encoder.parameters()) + list(classifier.parameters())}
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(set(seen), every)
        logits.sum().backward()
        optimizer.step()
        self.assertIn("theta_delta_max", classifier.quantum_stats())
        self.assertTrue(0.0 < classifier.pqc_gate_value() < 1.0)
        encoder.to("cpu")
        classifier.to("cpu")

    def test_circuit_parameters_actually_train(self):
        from main import build_model, build_optimizer
        import torch.nn.functional as F

        x = torch.randn(40, 8)
        neighbors = torch.randint(0, 40, (40, 5))
        neighbors[:, 0] = torch.arange(40)
        y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
        cfg = small_config()
        encoder, classifier = build_model(8, 6, 3, cfg, torch.device("cpu"))
        optimizer = build_optimizer(encoder, classifier, cfg)
        for _ in range(20):
            loss = F.cross_entropy(classifier(encoder(x, neighbors)), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertGreater(classifier.quantum_stats()["theta_delta_max"], 0.05)

    def test_chunked_gradient_matches_full_batch(self):
        from spatiaq.engine import mask_genes
        from main import build_model, chunked_training_step, full_batch_training_step

        x = torch.randn(29, 8)
        neighbors = torch.randint(0, 29, (29, 5))
        neighbors[:, 0] = torch.arange(29)
        train_index = torch.tensor([1, 2, 5, 9, 14, 20, 28])
        y = torch.tensor([0, 1, 2, 0, 1, 2, 0])
        cfg = small_config()
        torch.manual_seed(0)
        encoder, classifier = build_model(8, 6, 3, cfg, torch.device("cpu"))
        torch.manual_seed(1)
        mask_pair = mask_genes(x, 6, cfg.mask_ratio)
        params = list(encoder.parameters()) + list(classifier.parameters())
        for p in params:
            p.grad = None
        full_batch_training_step(encoder, classifier, x, neighbors, train_index, y, 6, cfg, mask_override=mask_pair)
        reference = [None if p.grad is None else p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        chunked_training_step(encoder, classifier, x, neighbors, train_index, y, 6, cfg, 7, mask_override=mask_pair)
        for p, g in zip(params, reference):
            if g is not None:
                self.assertTrue(torch.allclose(p.grad, g, atol=1e-5, rtol=1e-4))

    def test_only_this_head_exists(self):
        from spatiaq.models import MultiClassHead

        with self.assertRaises(ValueError):
            MultiClassHead(16, 3, "linear")


if __name__ == "__main__":
    unittest.main()
