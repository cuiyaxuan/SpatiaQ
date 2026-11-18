"""Donor-shared Spatial Transformer with a differentiable statevector head."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _logit(value, eps=1e-4):
    value = min(max(float(value), eps), 1.0 - eps)
    return math.log(value / (1.0 - value))


class QuantumInspiredWalk(nn.Module):
    def __init__(self, width, steps=3, walk_time=1.0, alpha=0.2):
        super().__init__()
        self.steps = int(steps)
        self.walk_time = float(walk_time)
        self.gate_logit = nn.Parameter(torch.tensor(_logit(alpha), dtype=torch.float32))
        self.proj = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, center, neighbours):
        real, imag = center, torch.zeros_like(center)
        neighbour_real = neighbours
        neighbour_imag = torch.zeros_like(neighbours)
        dt = self.walk_time / max(1, self.steps)
        for _ in range(self.steps):
            lap_real = real - neighbour_real.mean(dim=1)
            neighbour_lap_real = neighbour_real - real.unsqueeze(1)
            imag = imag - dt * lap_real
            neighbour_imag = neighbour_imag - dt * neighbour_lap_real
            lap_imag = imag - neighbour_imag.mean(dim=1)
            neighbour_lap_imag = neighbour_imag - imag.unsqueeze(1)
            real = real + dt * lap_imag
            neighbour_real = neighbour_real + dt * neighbour_lap_imag
        target = center.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)
        scale = (
            real.pow(2).mean(1, keepdim=True) + imag.pow(2).mean(1, keepdim=True)
        ).sqrt().clamp_min(1e-6)
        walked = self.norm(
            self.proj(torch.cat([real * target / scale, imag * target / scale], dim=-1))
        )
        return center + torch.sigmoid(self.gate_logit) * walked


def _ry(angle):
    c, s = torch.cos(angle / 2), torch.sin(angle / 2)
    gate = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    return torch.complex(gate, torch.zeros_like(gate))


def _rz(angle):
    zeros = torch.zeros_like(angle)
    phase0 = torch.complex(torch.cos(-angle / 2), torch.sin(-angle / 2))
    phase1 = torch.complex(torch.cos(angle / 2), torch.sin(angle / 2))
    return torch.stack([
        torch.stack([phase0, torch.complex(zeros, zeros)], -1),
        torch.stack([torch.complex(zeros, zeros), phase1], -1),
    ], -2)


def _observable_signs(n_cells):
    supports = [(q,) for q in range(n_cells)] + [(0, q) for q in range(1, n_cells)]
    basis = np.arange(2 ** n_cells)
    columns = []
    for support in supports:
        parity = np.zeros_like(basis)
        for qubit in support:
            parity ^= (basis >> qubit) & 1
        columns.append(1.0 - 2.0 * parity)
    return np.stack(columns, axis=1)


class NeighbourhoodCircuit(nn.Module):
    """Nine-qubit star-RZZ statevector circuit, simulated in PyTorch."""

    def __init__(self, n_cells=9, n_layers=3, theta_init=math.pi / 4):
        super().__init__()
        if not 2 <= n_cells <= 12:
            raise ValueError("n_cells must be between 2 and 12")
        self.n_cells = int(n_cells)
        self.n_layers = int(n_layers)
        self.edges = [(0, q) for q in range(1, self.n_cells)]
        theta = (2 * torch.rand(self.n_layers, 2, 3) - 1) * float(theta_init)
        self.theta = nn.Parameter(theta)
        self.register_buffer("theta_initial", theta.detach().clone())
        basis = np.arange(2 ** self.n_cells)
        edge_signs = np.stack([
            (1.0 - 2.0 * ((basis >> a) & 1)) * (1.0 - 2.0 * ((basis >> b) & 1))
            for a, b in self.edges
        ])
        self.register_buffer(
            "edge_signs", torch.tensor(edge_signs, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "observable_signs",
            torch.tensor(_observable_signs(self.n_cells), dtype=torch.float32),
            persistent=False,
        )

    @property
    def n_observables(self):
        return int(self.observable_signs.shape[1])

    def _apply_gate(self, state, gates, qubit):
        batch = state.shape[0]
        axis = 1 + self.n_cells - 1 - qubit
        tensor = state.reshape(batch, *([2] * self.n_cells)).movedim(axis, -1)
        tensor = torch.einsum("bij,b...j->b...i", gates, tensor)
        return tensor.movedim(-1, axis).reshape(batch, -1)

    def forward(self, data_angles, edge_angles):
        batch = data_angles.shape[0]
        state = torch.zeros(
            batch, 2 ** self.n_cells, dtype=torch.complex64, device=data_angles.device
        )
        state[:, 0] = 1.0
        theta = self.theta.float()
        trainable = torch.matmul(
            _ry(theta[..., 2]), torch.matmul(_rz(theta[..., 1]), _ry(theta[..., 0]))
        )
        data = torch.matmul(_rz(data_angles[..., 1]), _ry(data_angles[..., 0]))
        for layer in range(self.n_layers):
            for qubit in range(self.n_cells):
                role = 0 if qubit == 0 else 1
                state = self._apply_gate(
                    state, torch.matmul(trainable[layer, role], data[:, qubit, layer]), qubit
                )
            if layer < self.n_layers - 1:
                phase = -0.5 * (edge_angles[:, layer] @ self.edge_signs)
                state = state * torch.complex(torch.cos(phase), torch.sin(phase))
        probability = state.real.square() + state.imag.square()
        return probability @ self.observable_signs

    def diagnostics(self):
        delta = (self.theta.detach() - self.theta_initial).abs()
        return {
            "theta_delta_mean": float(delta.mean().cpu()),
            "theta_delta_max": float(delta.max().cpu()),
        }


class SpatialQuantumHybridHead(nn.Module):
    def __init__(self, width, n_classes, n_cells=9, n_layers=3, alpha=0.2):
        super().__init__()
        self.width = int(width)
        self.n_cells = int(n_cells)
        self.n_layers = int(n_layers)
        self.circuit = NeighbourhoodCircuit(n_cells, n_layers)
        self.angle_proj = nn.Linear(width, n_layers * 2)
        self.angle_norm = nn.LayerNorm(n_layers * 2)
        self.edge_mlp = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, n_layers))
        self.classical = nn.Linear(width, n_classes)
        self.quantum_readout = nn.Linear(self.circuit.n_observables, n_classes)
        self.gate_logit = nn.Parameter(torch.tensor(_logit(alpha), dtype=torch.float32))

    def forward(self, tokens):
        if tokens.dim() != 3 or tokens.shape[1] != self.n_cells:
            raise ValueError(f"unexpected token shape {tuple(tokens.shape)}")
        embedding, coords = tokens[..., :-2], tokens[..., -2:]
        angles = math.pi * torch.tanh(self.angle_norm(self.angle_proj(embedding)))
        angles = angles.view(len(tokens), self.n_cells, self.n_layers, 2)
        a = torch.zeros(len(self.circuit.edges), dtype=torch.long, device=tokens.device)
        b = torch.arange(1, self.n_cells, dtype=torch.long, device=tokens.device)
        distance = (coords[:, a] - coords[:, b]).norm(dim=-1)
        similarity = F.cosine_similarity(embedding[:, a], embedding[:, b], dim=-1)
        edge_features = torch.stack([distance, similarity], dim=-1)
        edge_angles = (math.pi * torch.sigmoid(self.edge_mlp(edge_features))).transpose(1, 2)
        quantum = self.quantum_readout(self.circuit(angles, edge_angles))
        return self.classical(embedding[:, 0]) + torch.sigmoid(self.gate_logit) * quantum

    def diagnostics(self):
        return {
            "quantum_gate": float(torch.sigmoid(self.gate_logit).detach().cpu()),
            **self.circuit.diagnostics(),
        }


class SpatialQuantumHybridModel(nn.Module):
    def __init__(self, input_dim, gene_dim, n_classes, width=256, heads=8, layers=4,
                 n_cells=9, quantum_layers=3):
        super().__init__()
        self.gene_dim = int(gene_dim)
        self.input_proj = nn.Linear(input_dim, width)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=4 * width,
            batch_first=True, dropout=0.0, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(width)
        self.walk = QuantumInspiredWalk(width)
        self.head = SpatialQuantumHybridHead(width, n_classes, n_cells, quantum_layers)
        self.decoder = nn.Linear(width, gene_dim)

    def encode_tokens(self, x_all, neighbour_index):
        raw_tokens = x_all[neighbour_index]
        encoded = self.norm(self.encoder(self.input_proj(raw_tokens)))
        center = self.walk(encoded[:, 0], encoded[:, 1:])
        embedding = torch.cat([center.unsqueeze(1), encoded[:, 1:]], dim=1)
        coords = raw_tokens[..., -2:]
        return torch.cat([embedding, coords - coords[:, :1]], dim=-1)

    def forward(self, x_all, neighbour_index):
        return self.head(self.encode_tokens(x_all, neighbour_index))

    def reconstruct(self, x_all, neighbour_index):
        return self.decoder(self.encode_tokens(x_all, neighbour_index)[:, 0, :-2])

    def diagnostics(self):
        return {
            "walk_gate": float(torch.sigmoid(self.walk.gate_logit).detach().cpu()),
            **self.head.diagnostics(),
        }


def optimizer(model, lr, head_lr, quantum_lr, gate_lr):
    groups = {"encoder": [], "head": [], "quantum": [], "gate": []}
    for name, parameter in model.named_parameters():
        if name.endswith("gate_logit"):
            groups["gate"].append(parameter)
        elif name.endswith("theta"):
            groups["quantum"].append(parameter)
        elif name.startswith("head."):
            groups["head"].append(parameter)
        else:
            groups["encoder"].append(parameter)
    rates = {"encoder": lr, "head": head_lr, "quantum": quantum_lr, "gate": gate_lr}
    return torch.optim.Adam([
        {"params": values, "lr": rates[key], "name": key}
        for key, values in groups.items() if values
    ])
