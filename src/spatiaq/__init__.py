"""SpatiaQ: spatial quantum-hybrid classification with QUBO/QAOA spatial smoothing.

The package holds the method code shared by the published experiments.  Two code generations
are kept side by side, unchanged apart from their imports, so every experiment reproduces exactly:

v10 pipeline (PRAD, Breast Xenium, SEA-AD slice split)
    spatiaq.quantum_circuit   neighbourhood circuit definition, NumPy reference simulator, Qiskit export
    spatiaq.models            SpatialTransformer encoder + spatial_q_hybrid head (PyTorch)
    spatiaq.engine            masked-gene and spatial-consistency losses
    spatiaq.qubo              ordinal QUBO, kNN graph, simulated annealing, QAOA statevector
    spatiaq.qaoa_angles       robust QAOA angle training
    spatiaq.qaoa_solver       block-wise QAOA descent, smoothed posteriors
    spatiaq.soft_evaluation   calibration / ordinal / spatial soft-label metrics and figures
    spatiaq.spatial_split     layer-aware spatial train/test split
    spatiaq.metrics           ARI, NMI, ..., MCC, PR-AUC
    spatiaq.utils             spatial neighbours, kNN label refinement
    spatiaq.predictions_io    reading saved predictions

v11 pipeline (spatialLIBD LOSO, SEA-AD donor split)
    spatiaq.hybrid.model      SpatialQuantumHybridModel (PyTorch)
    spatiaq.hybrid.qaoa_core  ordinal QUBO + constraint-preserving QAOA

Submodules are imported on demand (``from spatiaq.qubo import anneal``); importing ``spatiaq``
itself loads neither PyTorch nor matplotlib.
"""

__version__ = "0.1.0"

V10_MODULES = (
    "quantum_circuit", "models", "engine", "qubo", "qaoa_angles", "qaoa_solver",
    "soft_evaluation", "spatial_split", "metrics", "utils", "predictions_io",
)
V11_MODULES = ("hybrid.model", "hybrid.qaoa_core")

__all__ = ["__version__", "V10_MODULES", "V11_MODULES"]
