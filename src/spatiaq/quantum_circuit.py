"""Single source of truth for the neighbourhood circuit of the spatial_q_hybrid head.

One qubit per cell of the 9-cell neighbourhood (centre = qubit 0).  The same gate list is used by
  * the PyTorch statevector simulator in models.py (training),
  * the NumPy reference simulator below (unit tests),
  * the Qiskit exporter below (hardware export).

Conventions (identical to Qiskit): qubit q is bit q of the basis-state index (little endian);
RY(a) = [[cos(a/2), -sin(a/2)], [sin(a/2), cos(a/2)]]; RZ(a) = diag(exp(-i a/2), exp(+i a/2)).

This module needs only NumPy; Qiskit is imported lazily by the exporter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

def ry_matrix(angle: float) -> np.ndarray:
    c, s = np.cos(angle / 2.0), np.sin(angle / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz_matrix(angle: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])


def qubit_axis(n_qubits: int, qubit: int) -> int:
    """Axis of ``qubit`` in a C-ordered (2,)*n reshape of a little-endian state."""
    return n_qubits - 1 - qubit


def apply_single_qubit(state: np.ndarray, gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    tensor = state.reshape((2,) * n_qubits)
    axis = qubit_axis(n_qubits, qubit)
    tensor = np.moveaxis(tensor, axis, -1)
    tensor = np.einsum("ij,...j->...i", gate, tensor)
    tensor = np.moveaxis(tensor, -1, axis)
    return tensor.reshape(-1)


# =========================================================================== v5 (A)
# Neighbourhood circuit: qubit 0 = centre cell, qubits 1..K = its K spatial
# neighbours (sorted by distance).  Every qubit encodes ITS OWN cell; two-qubit
# RZZ entanglers are placed on the spatial graph (star centre-neighbour edges),
# with angles computed from the cells' distance and expression similarity.
#
# Layer l = 0 .. L-1, for every qubit q:
#   RY(x[q, l, 0])  RZ(x[q, l, 1])                      data (that cell's embedding)
#   RY(t[l, r, 0])  RZ(t[l, r, 1])  RY(t[l, r, 2])      trainable, r = 0 centre / 1 neighbour
# then (if l < L-1) RZZ(phi[l, e]) on every edge e.
# RZZ(phi) = exp(-i phi/2 Z_a Z_b).  Measured: Z_0, Z_j, Z_0 Z_j (j = 1..K).
NEIGHBOURHOOD_ENTANGLEMENTS = ("star", "random", "none")


@dataclass(frozen=True)
class NeighborhoodConfig:
    n_cells: int = 9
    n_layers: int = 3
    entanglement: str = "star"
    seed: int = 0

    def __post_init__(self):
        if not 2 <= int(self.n_cells) <= 12:
            raise ValueError("n_cells must be between 2 and 12")
        if int(self.n_layers) < 1:
            raise ValueError("n_layers must be at least 1")
        if self.entanglement not in NEIGHBOURHOOD_ENTANGLEMENTS:
            raise ValueError(f"entanglement must be one of {NEIGHBOURHOOD_ENTANGLEMENTS}")


def neighborhood_edges(cfg: NeighborhoodConfig) -> List[Tuple[int, int]]:
    k = cfg.n_cells - 1
    if cfg.entanglement == "none":
        return []
    if cfg.entanglement == "star":
        return [(0, j) for j in range(1, cfg.n_cells)]
    # random: same number of edges, chosen among neighbour-neighbour pairs, so the
    # entangling graph carries no information about the centre's neighbourhood.
    candidates = [(i, j) for i in range(1, cfg.n_cells) for j in range(i + 1, cfg.n_cells)]
    rng = np.random.default_rng(cfg.seed)
    chosen = rng.choice(len(candidates), size=min(k, len(candidates)), replace=False)
    return [candidates[int(index)] for index in sorted(chosen)]


def neighborhood_observables(cfg: NeighborhoodConfig) -> List[Tuple[int, ...]]:
    k = cfg.n_cells
    return [(0,)] + [(j,) for j in range(1, k)] + [(0, j) for j in range(1, k)]


def neighborhood_ops(cfg: NeighborhoodConfig) -> List[tuple]:
    ops = []
    edges = neighborhood_edges(cfg)
    for layer in range(cfg.n_layers):
        for q in range(cfg.n_cells):
            role = 0 if q == 0 else 1
            ops.append(("ry", q, ("x", q, layer, 0)))
            ops.append(("rz", q, ("x", q, layer, 1)))
            ops.append(("ry", q, ("theta", layer, role, 0)))
            ops.append(("rz", q, ("theta", layer, role, 1)))
            ops.append(("ry", q, ("theta", layer, role, 2)))
        if layer < cfg.n_layers - 1:
            for e, pair in enumerate(edges):
                ops.append(("rzz", pair, ("phi", layer, e)))
    return ops


def z_string_signs_from_supports(n_qubits: int, supports) -> np.ndarray:
    basis = np.arange(2 ** n_qubits)
    columns = []
    for support in supports:
        parity = np.zeros_like(basis)
        for q in support:
            parity ^= (basis >> q) & 1
        columns.append(1.0 - 2.0 * parity)
    return np.stack(columns, axis=1)


def numpy_neighborhood_features(cfg: NeighborhoodConfig, x: np.ndarray, theta: np.ndarray,
                                phi: np.ndarray) -> np.ndarray:
    """Reference simulator; x (n_cells, L, 2), theta (L, 2, 3), phi (L, n_edges)."""
    n = cfg.n_cells
    x = np.asarray(x, dtype=np.float64).reshape(n, cfg.n_layers, 2)
    theta = np.asarray(theta, dtype=np.float64).reshape(cfg.n_layers, 2, 3)
    edges = neighborhood_edges(cfg)
    phi = np.asarray(phi, dtype=np.float64).reshape(cfg.n_layers, max(len(edges), 0)) if edges else None
    state = np.zeros(2 ** n, dtype=np.complex128)
    state[0] = 1.0
    basis = np.arange(2 ** n)
    for op in neighborhood_ops(cfg):
        if op[0] == "rzz":
            (a, b), ref = op[1], op[2]
            sign = (1.0 - 2.0 * ((basis >> a) & 1)) * (1.0 - 2.0 * ((basis >> b) & 1))
            state = state * np.exp(-0.5j * phi[ref[1], ref[2]] * sign)
            continue
        name, qubit, ref = op
        angle = x[ref[1], ref[2], ref[3]] if ref[0] == "x" else theta[ref[1], ref[2], ref[3]]
        gate = ry_matrix(angle) if name == "ry" else rz_matrix(angle)
        state = apply_single_qubit(state, gate, qubit, n)
    signs = z_string_signs_from_supports(n, neighborhood_observables(cfg))
    return (np.abs(state) ** 2) @ signs


def build_qiskit_neighborhood(cfg: NeighborhoodConfig, theta: np.ndarray):
    """Return (QuantumCircuit, ParameterVector x, ParameterVector phi) for hardware export."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    theta = np.asarray(theta, dtype=np.float64).reshape(cfg.n_layers, 2, 3)
    edges = neighborhood_edges(cfg)
    x = ParameterVector("x", cfg.n_cells * cfg.n_layers * 2)
    phi = ParameterVector("phi", max(1, cfg.n_layers * len(edges)))
    circuit = QuantumCircuit(cfg.n_cells, name="neighbourhood_pqc")
    for op in neighborhood_ops(cfg):
        if op[0] == "rzz":
            (a, b), ref = op[1], op[2]
            circuit.rzz(phi[ref[1] * len(edges) + ref[2]], a, b)
            continue
        name, qubit, ref = op
        if ref[0] == "x":
            angle = x[(ref[1] * cfg.n_layers + ref[2]) * 2 + ref[3]]
        else:
            angle = float(theta[ref[1], ref[2], ref[3]])
        (circuit.ry if name == "ry" else circuit.rz)(angle, qubit)
    return circuit, x, phi


def describe_neighborhood(cfg: NeighborhoodConfig) -> dict:
    edges = neighborhood_edges(cfg)
    return {
        "n_qubits": cfg.n_cells,
        "n_layers": cfg.n_layers,
        "entanglement": cfg.entanglement,
        "edges": edges,
        "n_two_qubit_gates": len(edges) * (cfg.n_layers - 1),
        "n_observables": len(neighborhood_observables(cfg)),
        "n_trainable_circuit_parameters": cfg.n_layers * 2 * 3,
    }
