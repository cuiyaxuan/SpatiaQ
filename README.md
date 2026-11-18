# SpatiaQ

**Hybrid quantum–classical classification with QUBO/QAOA spatial smoothing for spatial transcriptomics.**

SpatiaQ is the code behind *Hybrid quantum–classical learning maps cortical layers from sparse spatial
transcriptomic annotations* (Yaxuan Cui, 2026). It labels every cell or spot of a spatial
transcriptomics section from a small set of annotated cells, in two stages:

1. **Classifier.** A spatial Transformer encodes each cell together with its 8 spatial neighbours. A
   `spatial_q_hybrid` head adds gated logits from a 9-qubit, star-entangled, data-re-uploading
   circuit to classical logits. The circuit is simulated exactly as a differentiable statevector in
   PyTorch; Qiskit is needed only to export it.
2. **Spatial smoothing.** The classifier probabilities define an ordinal QUBO on a k-nearest-neighbour
   graph:

   ```text
   E(y) = Σ_i −log p(i, y_i) + λ Σ_(i,j ∈ kNN) W(y_i, y_j)
   ```

   W = 0 for the same class, 1 for adjacent classes and w2 for classes two or more steps apart. The
   QUBO is solved block by block with QAOA. The QAOA uses an ordinal XY path mixer that keeps every
   cell one-hot, and its angles are trained only on unlabeled QUBO patches.

## Installation

Requires Python ≥ 3.8 and PyTorch ≥ 1.12 (the experiments use Python ≥ 3.9). Install PyTorch first,
choosing the CUDA build for your machine (see pytorch.org), then:

```bash
git clone https://github.com/cuiyaxuan/SpatiaQ.git
cd SpatiaQ
pip install .                    # the method package
pip install ".[experiments]"     # + anndata / scanpy / h5py, needed by experiments/
```

To add SpatiaQ to an environment that already holds the dependencies, without touching any of them:

```bash
python -m pip install --no-deps .
# or, on a machine without internet, the wheel attached to the GitHub Release:
python -m pip install --no-deps spatiaq-0.1.0-py3-none-any.whl
```

Check the installation:

```bash
python -m spatiaq info           # versions, CUDA, and an import check of every module
python -m pytest tests           # package tests (torch tests are skipped if torch is missing)
```

### On a Slurm cluster

Three helper scripts build and check one environment for the package and all five experiments:

```bash
bash setup_env.sh                # create ./.venv and install (login node is fine; needs internet)
source activate_env.sh           # in every new shell, and before every sbatch
sbatch check_env_gpu.sh          # on a GPU node: imports, GPU, all unit tests; log ends with SPATIAQ_ENV_OK
```

If your cluster provides Python through modules, choose it with `PY_MODULE`, for example
`PY_MODULE=python/gpu/3.11.5 bash setup_env.sh`. `activate_env.sh` keeps only that interpreter's
`lib/` directory on `LD_LIBRARY_PATH`, so CUDA libraries from the module cannot shadow the ones
installed with PyTorch. Do not load the Python module again after activating.

## Quick example: ordinal QUBO smoothing of classifier output

```python
import numpy as np
from spatiaq.qubo import anneal, knn_graph, ordinal_penalty

# coords: (n_cells, 2) spatial coordinates; prob: (n_cells, n_classes) classifier probabilities
classes = order = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]
graph = knn_graph(coords, 50)
weights = ordinal_penalty(classes, order, w1=1.0, w2=3.0)
labels = anneal(-np.log(np.clip(prob, 1e-9, 1)), graph, weights, lam=1.0 * 8 / 50, sweeps=40, seed=0)
```

The experiment drivers show how to run the QAOA solver (`spatiaq.qaoa_solver`,
`spatiaq.hybrid.qaoa_core`) and how to train the classifiers (`spatiaq.models`, `spatiaq.hybrid.model`).

## Package layout

Two code generations are kept side by side. Each is a verbatim copy of the code used for the
reported runs; only the imports were changed, so every experiment reproduces exactly.

| Module | Contents | Used by |
|---|---|---|
| `spatiaq.quantum_circuit` | circuit definition, NumPy reference simulator, Qiskit export | v10 |
| `spatiaq.models` | `SpatialTransformer`, `MultiClassHead` (`spatial_q_hybrid`) | v10 |
| `spatiaq.engine` | masked-gene modelling and spatial-consistency losses | v10 |
| `spatiaq.qubo` | ordinal QUBO, kNN graph, simulated annealing, QAOA statevector | v10 |
| `spatiaq.qaoa_angles`, `spatiaq.qaoa_solver` | robust angle training, block-wise QAOA descent | v10 |
| `spatiaq.soft_evaluation`, `spatiaq.metrics` | calibration / ordinal / spatial metrics; ARI … PR-AUC | v10 |
| `spatiaq.spatial_split`, `spatiaq.utils`, `spatiaq.predictions_io` | splits, neighbours, result I/O | v10 |
| `spatiaq.hybrid.model` | `SpatialQuantumHybridModel` | v11 |
| `spatiaq.hybrid.qaoa_core` | ordinal QUBO + constraint-preserving QAOA | v11 |

## Data

The datasets are public; they are not redistributed here. The experiments read AnnData (`.h5ad`)
files prepared from them, located through one environment variable per experiment:

| Experiment | Dataset (source) | Variable | Files the scripts expect |
|---|---|---|---|
| `Slice_SEAAD`, `Donor_SEAAD` | SEA-AD middle temporal gyrus MERFISH, Allen Institute ([SEA-AD downloads](https://portal.brain-map.org/explore/seattle-alzheimers-disease/seattle-alzheimers-disease-brain-cell-atlas-download)) | `DATA_PATH` | `SEAAD_MTG_MERFISH.2024-12-11.h5ad` with `obs["Section"]`, `obs["Donor ID"]`, `obs["Layer annotation"]`, `obsm["spatial"]` |
| `spatialLIBD_LOSO_HVG3000` | Human DLPFC 10x Visium, 12 sections (Maynard et al., *Nat Neurosci* 2021; [spatialLIBD](http://research.libd.org/spatialLIBD)) | `DATA_DIR` | `<section>.h5ad` and `<section>_diag10.h5ad` for the 12 sections in `donor_map.json` |
| `BreastXenium_QAOA_v2_metrics` | 10x Xenium FFPE human breast cancer (Janesick et al., *Nat Commun* 2023; [10x dataset page](https://www.10xgenomics.com/products/xenium-in-situ/preview-dataset-human-breast)) | `DATA_ROOT` | `<dataset>*_diag20.h5ad` and `<dataset>*_full.h5ad` for `Replicate1`, `Replicate2`, `Situ` |
| `PRAD_QAOA_MetricsSpatial` | Prostate adenocarcinoma (PRAD) spatial transcriptomics — *source: TODO* | `DATA_ROOT` | `preprocessed_PRAD.h5ad`, `preprocessed_PRAD_mid30.h5ad`, `preprocessed_PRAD_annotation_covered_roi5_subset.h5ad` |

The `diag*`, `mid30` and `roi5` files are the sparse annotated training subsets used in the paper;
each experiment's README describes them and the leakage checks applied.

## Reproducing the paper

`experiments/` contains the complete pipelines behind the reported results: Slurm scripts,
dataset-specific configuration, training, QUBO selection, QAOA, collection and plotting. They import
the method code from `spatiaq`.

| Folder | Data | Code generation | Entry point |
|---|---|---|---|
| `PRAD_QAOA_MetricsSpatial` | prostate (PRAD) | v10 | `submit_all.sh` |
| `BreastXenium_QAOA_v2_metrics` | breast Xenium | v10 | `submit_all.sh` |
| `Slice_SEAAD` | SEA-AD MTG MERFISH, section split | v10 | `run_smoke.sh`, then `submit_all.sh` |
| `spatialLIBD_LOSO_HVG3000` | spatialLIBD DLPFC, leave-one-section-out | v11 | `submit_with_smoke.sh` / `submit_all.sh` |
| `Donor_SEAAD` | SEA-AD MTG MERFISH, donor split | v11 | `submit_with_smoke_v11.sh` / `submit_all_v11.sh` |

```bash
source activate_env.sh                       # or: export PYTHON_BIN=/path/to/python with spatiaq installed
export DATA_PATH=/path/to/SEAAD_MTG_MERFISH.2024-12-11.h5ad
cd experiments/Donor_SEAAD
bash submit_with_smoke_v11.sh
```

Run every script from inside its folder. The scripts use `PYTHON_BIN` (default: `python` on `PATH`;
`Slice_SEAAD` activates the conda env `$CONDA_ENV` instead, and `spatialLIBD_LOSO_HVG3000` prefers
its own `.venv`). The Slurm headers name the partitions of the cluster the results were produced on
(`h100-single` for GPU jobs, `general` for CPU jobs); pass `-A <account> -p <partition>` to
`sbatch`, set `SBATCH_PARTITION`, or edit the headers for your cluster. See
[`REPRODUCE.md`](REPRODUCE.md) for the step-by-step guide ([中文](REPRODUCE_zh.md)).

**Hardware.** Training used one NVIDIA H100 per job with 8–16 CPU cores and 128–200 GB RAM; one
training job takes roughly 1–5 hours, depending on the dataset. The QUBO selection and QAOA stages
are exact statevector simulations on the CPU.

`experiments/plot_spatial_results.py` draws one `scanpy.pl.spatial` PNG per section
(ground truth | classifier | QAOA-smoothed) for any of the five experiments once its results exist;
run `python plot_spatial_results.py --help` from `experiments/`.

### Checking a re-run

[`expected_results/`](expected_results/) holds the metric tables of the reference run (seed 42) for
each experiment. After a re-run, compare them with:

```bash
python -m spatiaq compare expected_results/PRAD_QAOA_MetricsSpatial \
    experiments/PRAD_QAOA_MetricsSpatial/results --pattern '*.csv' --atol 0.01
```

GPU training is not bit-for-bit deterministic, so a re-run differs slightly from the reference;
see [`expected_results/README.md`](expected_results/README.md) for the differences to expect.

## Tests

```bash
python -m pytest tests                                                # package
cd experiments/<name> && python -m unittest discover -s tests -t .   # experiment-specific
```

## Citation

If you use SpatiaQ, please cite:

> Yaxuan Cui. *Hybrid quantum–classical learning maps cortical layers from sparse spatial
> transcriptomic annotations.* 2026.

GitHub shows the same reference under "Cite this repository" (from [`CITATION.cff`](CITATION.cff)).

## License

MIT (see [`LICENSE`](LICENSE)).
