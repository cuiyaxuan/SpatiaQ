import os
from dataclasses import asdict, dataclass
from typing import Tuple


@dataclass
class Config:
    data_path: str = os.environ.get("DATA_PATH", "")
    output_dir: str = "results"
    section_key: str = "Section"
    donor_key: str = "Donor ID"
    label_key: str = "Layer annotation"
    spatial_key: str = "spatial"
    ordinal_labels: Tuple[str, ...] = ("L1", "L2", "L2/3", "L3", "L4", "L5", "L6", "WM")
    train_fractions: Tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
    test_side: str = "low"
    seed: int = 42
    device: str = "auto"

    k_neighbors: int = 8
    epochs: int = 200
    lr: float = 1e-4
    head_lr: float = 1e-3
    quantum_lr: float = 1e-2
    gate_lr: float = 1e-2
    mask_ratio: float = 0.3
    lambda_mgm: float = 0.5
    lambda_spatial: float = 0.3
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    spatial_layers: int = 3
    inference_batch_size: int = 2048
    train_chunk_size: int = 4096
    log_every: int = 20
    min_cells_per_layer_per_split: int = 1
    h5ad_compression: str = "gzip"
    resume: bool = True

    qubo_k: int = 50
    qubo_lams: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    qubo_w2s: Tuple[float, ...] = (1.0, 3.0)
    qaoa_block_size: int = 3
    qaoa_depth: int = 3
    qaoa_shots: int = 16
    qaoa_sweeps: int = 3

    def to_dict(self):
        value = asdict(self)
        for key in ("ordinal_labels", "train_fractions", "qubo_lams", "qubo_w2s"):
            value[key] = list(value[key])
        return value
