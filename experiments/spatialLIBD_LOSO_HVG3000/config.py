import os
from dataclasses import asdict, dataclass
from typing import Tuple


@dataclass
class Config:
    data_dir: str = os.environ.get("DATA_DIR", "")
    donor_map_path: str = "donor_map.json"
    output_dir: str = "results"
    label_key: str = "ground_truth"
    spatial_key: str = "spatial"
    section_key: str = "Section"
    donor_key: str = "Donor ID"
    ordinal_labels: Tuple[str, ...] = (
        "Layer_1", "Layer_2", "Layer_3", "Layer_4", "Layer_5", "Layer_6", "WM"
    )
    seed: int = 42
    device: str = "auto"

    # Every outer LOSO fold selects these genes from the three training diag10 files only.
    n_hvg: int = 3000
    expression_mode: str = "log1p_cpm"
    target_sum: float = 10000.0
    calibration_fraction: float = 0.15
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
    inference_batch_size: int = 1024
    train_chunk_size: int = 1024
    log_every: int = 20
    h5ad_compression: str = "gzip"
    resume: bool = True

    qubo_k: int = 50
    qubo_lams: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    qubo_w2s: Tuple[float, ...] = (1.0, 3.0)
    qaoa_block_size: int = 3
    qaoa_depth: int = 3
    qaoa_shots: int = 16
    qaoa_sweeps: int = 3

    ece_bins: int = 10
    boundary_k: int = 6
    selective_coverages: Tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.5)
    expression_eval_genes: int = 1000

    def to_dict(self):
        value = asdict(self)
        for key in (
            "ordinal_labels", "qubo_lams", "qubo_w2s", "selective_coverages"
        ):
            value[key] = list(value[key])
        return value
