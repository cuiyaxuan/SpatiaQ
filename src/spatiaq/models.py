"""Model of the final pipeline: spatial transformer encoder + quantum-inspired walk layer
+ hybrid spatial quantum head (spatial_q_hybrid).

  QuantumWalkLayer     quantum-inspired walk over the neighbourhood embeddings (encoder)
  NeighborhoodCircuit  differentiable simulator of the neighbourhood circuit
                       (one qubit per cell of the 9-cell neighbourhood, star entanglement;
                       definition in quantum_circuit.neighborhood_ops)
  SpatialQuantumHead   classical logits of the centre cell + gate * circuit logits

Only the modules of this model are kept; the code paths are unchanged from the version
that produced the published results, so training is reproducible.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantum_circuit import (
    NeighborhoodConfig,
    neighborhood_edges,
    neighborhood_observables,
    qubit_axis,
    z_string_signs_from_supports,
)


def _clamped_logit(value, eps=1e-4):
    value = min(max(float(value), eps), 1.0 - eps)
    return math.log(value / (1.0 - value))


class QuantumWalkLayer(nn.Module):
    """Quantum-inspired local walk over spatial neighborhood embeddings.

    Note: this is a 3-step explicit (symplectic Euler) integration of
    i dpsi/dt = L psi on each cell's star graph, applied independently to every
    feature channel.  It is a linear polynomial graph filter computed classically;
    it is not executed on, and cannot be exported to, quantum hardware.
    """

    def __init__(self, d_model, steps=3, walk_time=1.0, alpha=0.2, dropout=0.0):
        super().__init__()
        self.steps = int(steps)
        self.walk_time = float(walk_time)
        self.gate_logit = nn.Parameter(
            torch.tensor(_clamped_logit(alpha), dtype=torch.float32)
        )
        self.proj = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def graph_laplacian(x, neighbor_index=None, neighbor_z=None):
        if neighbor_z is not None:
            if neighbor_z.shape[1] == 0:
                return torch.zeros_like(x)
            return x - neighbor_z.mean(dim=1)

        if neighbor_index is None or neighbor_index.shape[1] <= 1:
            return torch.zeros_like(x)

        neigh_idx = neighbor_index[:, 1:]
        return x - x[neigh_idx].mean(dim=1)

    def forward(self, z, neighbor_index=None, neighbor_z=None):
        if self.steps <= 0 or self.walk_time <= 0:
            return z

        real = z
        imag = torch.zeros_like(z)
        dt = self.walk_time / float(self.steps)

        if neighbor_z is not None:
            neigh_real = neighbor_z
            neigh_imag = torch.zeros_like(neighbor_z)
            for _ in range(self.steps):
                center_lap_real = self.graph_laplacian(real, neighbor_z=neigh_real)
                neighbor_lap_real = neigh_real - real.unsqueeze(1)
                imag = imag - dt * center_lap_real
                neigh_imag = neigh_imag - dt * neighbor_lap_real

                center_lap_imag = self.graph_laplacian(imag, neighbor_z=neigh_imag)
                neighbor_lap_imag = neigh_imag - imag.unsqueeze(1)
                real = real + dt * center_lap_imag
                neigh_real = neigh_real + dt * neighbor_lap_imag
        else:
            for _ in range(self.steps):
                imag = imag - dt * self.graph_laplacian(real, neighbor_index)
                real = real + dt * self.graph_laplacian(imag, neighbor_index)

        target_rms = z.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
        walk_rms = (
            real.pow(2).mean(dim=1, keepdim=True)
            + imag.pow(2).mean(dim=1, keepdim=True)
        ).sqrt().clamp_min(1e-6)
        real = real * (target_rms / walk_rms)
        imag = imag * (target_rms / walk_rms)

        walked = self.proj(torch.cat([real, imag], dim=-1))
        walked = self.norm(walked)
        gate = torch.sigmoid(self.gate_logit)
        return z + gate * self.dropout(walked)

    def gate_value(self):
        return float(torch.sigmoid(self.gate_logit).detach().cpu().item())


def _ry(angle):
    """Batched real RY matrices, shape angle.shape + (2, 2)."""
    c = torch.cos(angle / 2.0)
    s = torch.sin(angle / 2.0)
    return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)


def _rz(angle):
    half = angle / 2.0
    zero = torch.zeros_like(half)
    minus = torch.complex(torch.cos(half), -torch.sin(half))
    plus = torch.complex(torch.cos(half), torch.sin(half))
    zero_c = torch.complex(zero, zero)
    return torch.stack(
        [torch.stack([minus, zero_c], dim=-1), torch.stack([zero_c, plus], dim=-1)], dim=-2
    )


# ===========================================================================
# Spatially structured entanglement over a cell's neighbourhood
# ===========================================================================
SPATIAL_HEADS = ("spatial_q_hybrid",)


def _split_tokens(z_tokens):
    """(N, 1+K, d+2) encoder output -> embeddings (N, 1+K, d), relative coords (N, 1+K, 2)."""
    return z_tokens[..., :-2], z_tokens[..., -2:]


class EdgeFeatures(nn.Module):
    """Per-edge features from the two cells: spatial distance and cosine similarity."""

    @staticmethod
    def forward(embeddings, coords, edges):
        a = torch.tensor([e[0] for e in edges], device=embeddings.device, dtype=torch.long)
        b = torch.tensor([e[1] for e in edges], device=embeddings.device, dtype=torch.long)
        distance = (coords[:, a, :] - coords[:, b, :]).norm(dim=-1)
        similarity = F.cosine_similarity(embeddings[:, a, :], embeddings[:, b, :], dim=-1)
        return torch.stack([distance, similarity], dim=-1)  # (N, E, 2)


class NeighborhoodCircuit(nn.Module):
    """Differentiable simulator of quantum_circuit.neighborhood_ops()."""

    def __init__(self, n_cells=9, n_layers=3, entanglement="star", theta_init=math.pi / 4, seed=0):
        super().__init__()
        self.spec = NeighborhoodConfig(int(n_cells), int(n_layers), entanglement, int(seed))
        self.n_cells = self.spec.n_cells
        self.n_layers = self.spec.n_layers
        self.edges = neighborhood_edges(self.spec)
        self.theta = nn.Parameter((2.0 * torch.rand(self.n_layers, 2, 3) - 1.0) * float(theta_init))
        self.register_buffer("theta_init_value", self.theta.detach().clone(), persistent=True)
        basis = np.arange(2 ** self.n_cells)
        if self.edges:
            signs = np.stack([
                (1.0 - 2.0 * ((basis >> a) & 1)) * (1.0 - 2.0 * ((basis >> b) & 1)) for a, b in self.edges
            ])
        else:
            signs = np.zeros((0, len(basis)))
        self.register_buffer("edge_signs", torch.tensor(signs, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "observable_signs",
            torch.tensor(z_string_signs_from_supports(self.n_cells, neighborhood_observables(self.spec)),
                         dtype=torch.float32),
            persistent=False,
        )

    @property
    def n_observables(self):
        return int(self.observable_signs.shape[1])

    def _apply_gate(self, state, gates, qubit):
        batch = state.shape[0]
        axis = 1 + qubit_axis(self.n_cells, qubit)
        tensor = state.reshape(batch, *([2] * self.n_cells)).movedim(axis, -1)
        tensor = torch.einsum("bij,b...j->b...i", gates, tensor)
        return tensor.movedim(-1, axis).reshape(batch, -1)

    def forward(self, angles, edge_angles):
        """angles (B, n_cells, L, 2); edge_angles (B, L, n_edges) -> features (B, 1+2K)."""
        batch = angles.shape[0]
        angles = angles.float()
        state = torch.zeros(batch, 2 ** self.n_cells, dtype=torch.complex64, device=angles.device)
        state[:, 0] = 1.0
        theta = self.theta.float()
        trainable = torch.matmul(
            _ry(theta[..., 2]).to(torch.complex64),
            torch.matmul(_rz(theta[..., 1]), _ry(theta[..., 0]).to(torch.complex64)),
        )  # (L, 2, 2, 2)
        data = torch.matmul(_rz(angles[..., 1]), _ry(angles[..., 0]).to(torch.complex64))  # (B, n, L, 2, 2)
        for layer in range(self.n_layers):
            for qubit in range(self.n_cells):
                role = 0 if qubit == 0 else 1
                gates = torch.matmul(trainable[layer, role], data[:, qubit, layer])
                state = self._apply_gate(state, gates, qubit)
            if self.edges and layer < self.n_layers - 1:
                phase = -0.5 * (edge_angles[:, layer, :].float() @ self.edge_signs)  # (B, 2**n)
                state = state * torch.complex(torch.cos(phase), torch.sin(phase))
        probabilities = state.real.pow(2) + state.imag.pow(2)
        return probabilities @ self.observable_signs

    def theta_stats(self):
        theta = self.theta.detach()
        delta = (theta - self.theta_init_value).abs()
        return {"theta_abs_max": float(theta.abs().max().cpu()),
                "theta_abs_mean": float(theta.abs().mean().cpu()),
                "theta_delta_max": float(delta.max().cpu()),
                "theta_delta_mean": float(delta.mean().cpu())}


class _SpatialBase(nn.Module):
    """Shared pieces: per-cell angles (same projection for every cell) and edge angles."""

    def __init__(self, d_model, n_cells, n_layers, edges):
        super().__init__()
        self.d_model = int(d_model)
        self.n_cells = int(n_cells)
        self.n_layers = int(n_layers)
        self.edges = list(edges)
        self.angle_proj = nn.Linear(self.d_model, self.n_layers * 2)
        self.angle_norm = nn.LayerNorm(self.n_layers * 2)
        self.edge_mlp = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, self.n_layers))
        self.edge_features = EdgeFeatures()

    def _check(self, z_tokens):
        if z_tokens.dim() != 3 or z_tokens.shape[1] != self.n_cells or z_tokens.shape[2] != self.d_model + 2:
            raise ValueError(
                f"spatial heads need encoder tokens of shape (N, {self.n_cells}, {self.d_model + 2}); "
                f"got {tuple(z_tokens.shape)} (is encoder.expose_tokens on and k_neighbors = n_cells - 1?)"
            )

    def cell_angles(self, embeddings):
        angles = math.pi * torch.tanh(self.angle_norm(self.angle_proj(embeddings)))
        return angles.view(embeddings.shape[0], self.n_cells, self.n_layers, 2)

    def edge_angles(self, embeddings, coords):
        if not self.edges:
            return embeddings.new_zeros(embeddings.shape[0], self.n_layers, 0)
        features = self.edge_features(embeddings, coords, self.edges)  # (N, E, 2)
        return (math.pi * torch.sigmoid(self.edge_mlp(features))).transpose(1, 2)  # (N, L, E)


class SpatialQuantumHead(_SpatialBase):
    """Serial (hybrid=False) or hybrid (classical(z_centre) + gate * quantum) neighbourhood circuit head."""

    is_reupload_quantum = True

    def __init__(self, d_model, n_classes, n_cells=9, n_layers=3, entanglement="star",
                 theta_init=math.pi / 4, hybrid=False, alpha=0.2, seed=0, dropout=0.0):
        circuit = NeighborhoodCircuit(n_cells, n_layers, entanglement, theta_init, seed)
        super().__init__(d_model, n_cells, n_layers, circuit.edges)
        self.circuit = circuit
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(circuit.n_observables, n_classes)
        self.hybrid = bool(hybrid)
        if self.hybrid:
            self.classical = nn.Linear(self.d_model, n_classes)
            self.gate_logit = nn.Parameter(torch.tensor(_clamped_logit(alpha), dtype=torch.float32))

    def quantum_features(self, z_tokens):
        self._check(z_tokens)
        embeddings, coords = _split_tokens(z_tokens)
        return self.circuit(self.cell_angles(embeddings), self.edge_angles(embeddings, coords))

    def classical_logits(self, z_tokens):
        return self.classical(z_tokens[:, 0, :-2])

    def quantum_logits(self, z_tokens):
        logits = self.readout(self.dropout(self.quantum_features(z_tokens)))
        return torch.sigmoid(self.gate_logit) * logits if self.hybrid else logits

    def forward(self, z_tokens):
        quantum = self.quantum_logits(z_tokens)
        return self.classical_logits(z_tokens) + quantum if self.hybrid else quantum

    def gate_value(self):
        return float(torch.sigmoid(self.gate_logit).detach().cpu().item()) if self.hybrid else math.nan


# ---------------------------------------------------------------------------
# Encoder and head wrapper
# ---------------------------------------------------------------------------
WALK_TYPES = ("quantum_inspired", "none")


class SpatialTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        gene_dim,
        d_model=256,
        n_heads=8,
        n_layers=4,
        dropout=0.0,
        use_quantum_walk=False,
        quantum_steps=3,
        quantum_time=1.0,
        quantum_alpha=0.2,
        walk_type="quantum_inspired",
        expose_tokens=False,
    ):
        super().__init__()
        # True for the spatial heads: forward() then returns every neighbourhood
        # token (centre first, walk applied to the centre) plus relative coordinates.
        self.expose_tokens = bool(expose_tokens)
        if walk_type not in WALK_TYPES:
            raise ValueError(f"walk_type must be one of {WALK_TYPES}")
        self.gene_dim = gene_dim
        self.input_proj = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            batch_first=True,
            dropout=dropout,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        walk_class = QuantumWalkLayer if use_quantum_walk and walk_type == "quantum_inspired" else None
        # The attribute keeps its historical name so legacy checkpoints load.
        self.quantum_walk = (
            walk_class(d_model, steps=quantum_steps, walk_time=quantum_time,
                       alpha=quantum_alpha, dropout=dropout)
            if walk_class is not None else None
        )
        self.gene_decoder = nn.Linear(d_model, gene_dim)

    def forward(self, x_all, neighbor_index):
        tokens = x_all[neighbor_index]
        z_tokens = self.input_proj(tokens)
        z_tokens = self.encoder(z_tokens)
        z_tokens = self.norm(z_tokens)
        center_z = z_tokens[:, 0, :]

        if self.quantum_walk is not None:
            center_z = self.quantum_walk(center_z, neighbor_z=z_tokens[:, 1:, :])

        if not self.expose_tokens:
            return center_z
        coords = tokens[..., -2:]  # normalised x, y are the last two input columns
        relative = coords - coords[:, :1, :]
        embeddings = torch.cat([center_z.unsqueeze(1), z_tokens[:, 1:, :]], dim=1)
        return torch.cat([embeddings, relative], dim=-1)

    def decode_gene(self, z):
        if z.dim() == 3:  # exposed tokens: decode the centre embedding
            z = z[:, 0, :-2]
        return self.gene_decoder(z)

    def quantum_gate_value(self):
        if self.quantum_walk is None:
            return math.nan
        return self.quantum_walk.gate_value()


HEAD_TYPES = SPATIAL_HEADS


class MultiClassHead(nn.Module):
    """Wrapper kept with the original signature (checkpoints / configs); only spatial_q_hybrid is built."""

    def __init__(
        self,
        d_model,
        n_classes,
        head_type="spatial_q_hybrid",
        n_qubits=6,
        pqc_layers=2,
        pqc_entanglement="ring",
        pqc_alpha=0.2,
        dropout=0.0,
        pqc_observables="z_zz",
        pqc_theta_init=math.pi / 4,
        train_shots=0,
        noise_p2q=0.0,
        noise_readout=0.0,
        eval_shots=0,
        fourier_features=512,
        seed=0,
        concat_classical_dim=32,
        concat_hidden_dim=64,
        spatial_cells=9,
        spatial_layers=3,
        spatial_entanglement="star",
    ):
        super().__init__()
        if head_type not in HEAD_TYPES:
            raise ValueError(f"this project only contains the spatial_q_hybrid head (got {head_type!r})")
        self.head_type = head_type
        self.head = SpatialQuantumHead(
            d_model, n_classes, n_cells=spatial_cells, n_layers=spatial_layers,
            entanglement=spatial_entanglement, theta_init=pqc_theta_init,
            hybrid=True, alpha=pqc_alpha, seed=seed, dropout=dropout,
        )

    def forward(self, z):
        return self.head(z)

    @property
    def is_reupload_quantum(self):
        return bool(getattr(self.head, "is_reupload_quantum", False))

    def pqc_gate_value(self):
        return self.head.gate_value()

    def set_noise_active(self, active):
        """No hardware-noise augmentation in this model (kept for the training loop)."""
        return None

    def quantum_stats(self):
        return self.head.circuit.theta_stats()


def build_param_groups(encoder, classifier, lr, head_lr, quantum_lr, gate_lr, weight_decay,
                       single_lr=False):
    """Optimizer groups.

    * gates  : every *gate_logit (walk and hybrid heads)       -> gate_lr, no decay
    * circuit: every trainable circuit angle (*theta)           -> quantum_lr, no decay
    * head   : remaining classifier parameters                  -> head_lr
    * encoder: remaining encoder parameters                     -> lr
    ``single_lr=True`` reproduces the original single-group Adam (lr for all).
    """
    params = list(encoder.named_parameters()) + [
        ("classifier." + name, p) for name, p in classifier.named_parameters()
    ]
    if single_lr:
        return [{"params": [p for _, p in params], "lr": lr, "weight_decay": weight_decay,
                 "name": "all"}]
    groups = {"gates": [], "circuit": [], "head": [], "encoder": []}
    for name, parameter in params:
        if name.endswith("gate_logit"):
            groups["gates"].append(parameter)
        elif name.endswith("theta"):
            groups["circuit"].append(parameter)
        elif name.startswith("classifier."):
            groups["head"].append(parameter)
        else:
            groups["encoder"].append(parameter)
    settings = {
        "gates": (gate_lr, 0.0),
        "circuit": (quantum_lr, 0.0),
        "head": (head_lr, weight_decay),
        "encoder": (lr, weight_decay),
    }
    return [
        {"params": groups[key], "lr": settings[key][0], "weight_decay": settings[key][1], "name": key}
        for key in ("encoder", "head", "circuit", "gates") if groups[key]
    ]
