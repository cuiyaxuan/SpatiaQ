import os
from dataclasses import asdict, dataclass
from typing import Tuple


@dataclass
class ExperimentConfig:
    """Configuration shared by all section/split experiments."""

    # A directory is accepted when it contains exactly one .h5ad file.
    # Only used when main.py is run directly; the run_*.sh / run_*.py drivers pass the data path explicitly.
    adata_path: str = os.environ.get("DATA_ROOT", "")
    output_dir: str = "./section_results_spatial_split"
    section_key: str = "Section"
    donor_key: str = "Donor ID"
    label_key: str = "Layer annotation"
    spatial_key: str = "spatial"
    # Held-out fractions 90 / 70 / 50 %  ->  train 10 / 30 / 50 %.
    test_fractions: Tuple[float, ...] = (0.90, 0.70, 0.50)
    test_side: str = "low"
    seed: int = 42
    device: str = "auto"

    k_neighbors: int = 8
    epochs: int = 200
    lr: float = 1e-4
    weight_decay: float = 0.0
    mask_ratio: float = 0.3
    lambda_mgm: float = 0.5
    lambda_spatial: float = 0.3
    refine_k: int = 50
    refine_threshold: float = 0.6
    inference_batch_size: int = 2048
    calibration_n_bins: int = 15
    ordinal_labels: Tuple[str, ...] = (
        "L1", "L2", "L2/3", "L3", "L4", "L5", "L6", "WM"
    )

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    dropout: float = 0.0
    use_quantum_walk: bool = True
    # quantum_inspired (original layer), diffusion (classical control) or none.
    walk_type: str = "quantum_inspired"
    quantum_steps: int = 3
    quantum_time: float = 1.0
    quantum_alpha: float = 0.2

    # The only head of this project: classical logits + gate * neighbourhood-circuit logits.
    classifier_head: str = "spatial_q_hybrid"
    n_qubits: int = 6
    pqc_layers: int = 3
    pqc_alpha: float = 0.2
    # linear (IBM heavy-hex friendly) | ring (all-to-all hardware) | none (ablation)
    pqc_entanglement: str = "linear"
    # z (n features) or z_zz (n + n(n-1)/2 features, same measurement setting)
    pqc_observables: str = "z_zz"
    pqc_theta_init: float = 0.7853981633974483  # uniform in [-pi/4, pi/4]
    fourier_features: int = 512
    # concat_* heads: MLP over [classical projection of z ; 21 circuit / bottleneck features]
    concat_classical_dim: int = 32
    concat_hidden_dim: int = 64
    # one qubit per neighbourhood cell (k_neighbors + 1 qubits)
    spatial_layers: int = 3
    spatial_entanglement: str = "star"  # star (spatial graph) | random | none

    # Optimizer groups (see models.build_param_groups).
    head_lr: float = 1e-3
    quantum_lr: float = 1e-2
    gate_lr: float = 1e-2
    single_lr: bool = False  # True reproduces the original single-lr Adam

    # Noise-aware training of reupload heads (all 0 = ideal simulator).
    train_shots: int = 0
    noise_p2q: float = 0.0
    noise_readout: float = 0.0
    noise_start_epoch: int = -1  # -1 -> epochs // 2
    eval_shots: int = 0

    # Build the kNN graph on every cell of the Section (labels only from train
    # cells).  False reproduces the original train-cells-only graph.
    transductive_graph: bool = True
    # Sections with more graph cells than this are trained in chunks with exact
    # gradient accumulation (same update as full batch, bounded GPU memory and
    # no CUDA launch-size limit).  0 disables chunking.
    train_chunk_size: int = 4096
    # none | log1p (applied to expression before training and inference)
    expr_transform: str = "none"

    log_every: int = 20
    min_cells_per_layer_per_split: int = 1
    save_h5ad: bool = True
    h5ad_compression: str = "gzip"
    save_checkpoints: bool = True
    resume: bool = True

    def to_dict(self):
        result = asdict(self)
        result["test_fractions"] = list(self.test_fractions)
        result["ordinal_labels"] = list(self.ordinal_labels)
        return result

    @classmethod
    def from_dict(cls, values):
        known = {key: value for key, value in dict(values).items() if key in cls.__dataclass_fields__}
        for key in ("test_fractions", "ordinal_labels"):
            if key in known and known[key] is not None:
                known[key] = tuple(known[key])
        return cls(**known)

    @property
    def effective_noise_start(self):
        return self.epochs // 2 if self.noise_start_epoch < 0 else self.noise_start_epoch

    @property
    def run_tag(self):
        walk = self.walk_type if self.use_quantum_walk else "none"
        tag = f"walk-{walk}_{self.classifier_head}"
        if self.classifier_head in {"reupload_pqc", "hybrid_reupload", "pqc", "hybrid_pqc",
                                    "concat_reupload"}:
            tag += f"_q{self.n_qubits}l{self.pqc_layers}{self.pqc_entanglement}"
        if self.classifier_head.startswith("spatial_"):
            tag += f"_cells{self.k_neighbors + 1}l{self.spatial_layers}"
            if self.classifier_head.startswith("spatial_q"):
                tag += f"_{self.spatial_entanglement}"
        if self.quantum_lr != 1e-2:
            tag += f"_qlr{self.quantum_lr:g}"
        if self.train_shots or self.noise_p2q or self.noise_readout:
            tag += f"_noise-s{self.train_shots}"
        return tag + f"_seed{self.seed}"
