# Reproducing the five experiments

This guide assumes a Slurm cluster with NVIDIA GPUs. 中文版：[`REPRODUCE_zh.md`](REPRODUCE_zh.md).

## What is in `experiments/`

| Folder | Data | Method code |
|---|---|---|
| `PRAD_QAOA_MetricsSpatial` | prostate (PRAD) | v10 → `spatiaq.*` |
| `BreastXenium_QAOA_v2_metrics` | breast Xenium | v10 → `spatiaq.*` |
| `Slice_SEAAD` | SEA-AD MTG MERFISH, section split | v10 → `spatiaq.*` |
| `spatialLIBD_LOSO_HVG3000` | spatialLIBD DLPFC, leave-one-section-out | v11 → `spatiaq.hybrid.*` |
| `Donor_SEAAD` | SEA-AD MTG MERFISH, donor split | v11 → `spatiaq.hybrid.*` |

- The modules in `src/spatiaq` are byte-for-byte the shared code of the original projects; only their
  import lines changed. Running "annealing → QAOA angle training → QAOA descent" on the same random
  input gives identical output hashes with the original code and with `spatiaq` (checked for v10 and v11).
- Everything else in each experiment folder (configuration, training drivers, QUBO/QAOA steps,
  collection, Slurm scripts, tests) is the original pipeline. Seeds, default parameters and the
  output layout are unchanged. Key names inside the output h5ad files (e.g.
  `uns["QuantumReuploadST_v11"]`) keep the original project names.

## 1. Get the code and the data

```bash
git clone https://github.com/cuiyaxuan/SpatiaQ.git
cd SpatiaQ
```

Prepare the input files listed in the **Data** section of the top-level [`README.md`](README.md).
Each experiment finds them through one environment variable:

| Experiment | Variable |
|---|---|
| `PRAD_QAOA_MetricsSpatial`, `BreastXenium_QAOA_v2_metrics` | `DATA_ROOT` (folder) |
| `Slice_SEAAD`, `Donor_SEAAD` | `DATA_PATH` (the SEA-AD MERFISH `.h5ad`) |
| `spatialLIBD_LOSO_HVG3000` | `DATA_DIR` (folder) |

A script whose variable is not set stops at once and says what to set.

## 2. Prepare the Python environment

Choose one of two ways.

### A. A new environment (`setup_env.sh` → `activate_env.sh` → `check_env_gpu.sh`)

Installing runs on the login node; everything that imports PyTorch runs on a compute node.

```bash
bash setup_env.sh               # 1. create ./.venv, install torch and ".[experiments]" (needs internet)
source activate_env.sh          # 2. activate (every new shell, and before every sbatch)
sbatch check_env_gpu.sh         # 3. on a GPU node: timed imports, a GPU computation, package + experiment tests
tail -f logs/spatiaq-check-*.log   # passes when the log ends with SPATIAQ_ENV_OK
```

Settings for `setup_env.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `PY_MODULE` | (none) | Lmod module that provides Python ≥ 3.9, e.g. `python/gpu/3.11.5` |
| `VENV_DIR` | `.venv` | where the environment goes (`activate_env.sh` reads the same variable) |
| `TORCH_SPEC` | `torch` | e.g. `TORCH_SPEC="torch==2.4.1"` |
| `TORCH_INDEX_URL` | (none) | PyTorch wheel index for a specific CUDA, e.g. `https://download.pytorch.org/whl/cu121` |

- `activate_env.sh` must be **sourced**. It sets `PYTHON_BIN` and keeps only the base interpreter's
  `lib/` on `LD_LIBRARY_PATH`. Cluster Python modules often add their own CUDA/NCCL libraries there;
  those shadow the CUDA libraries installed with PyTorch and make `import torch` hang. Do not load
  the Python module again after activating.
- Slurm jobs inherit the environment of the shell they are submitted from.
- `check_env_gpu.sh` asks for the partition `h100-single`; use `sbatch -p <gpu partition> check_env_gpu.sh`
  on other clusters.
- A new environment has newer NumPy / pandas / scanpy / PyTorch than the original runs, so re-run
  metrics differ a little more than GPU non-determinism alone would cause. For the closest match use B.

### B. An existing environment

`--no-deps` leaves every package already in the environment untouched:

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" -m pip install --no-deps .          # or the wheel from the GitHub Release
"$PYTHON_BIN" -m spatiaq info
"$PYTHON_BIN" -m unittest discover -s tests -v
```

Add `--force-reinstall` when replacing an earlier SpatiaQ install.

## 3. Run the experiments

Run each experiment **from inside its folder**. If `PYTHON_BIN` is not set:

| Experiment | Interpreter used |
|---|---|
| PRAD, BreastXenium, Donor_SEAAD | `python` on `PATH` |
| Slice_SEAAD | `module load conda` and the conda env `$CONDA_ENV` (default `pipeline`) |
| spatialLIBD | this folder's `.venv` if present, otherwise `python` on `PATH` |

The Slurm headers name the partitions of the original cluster: `h100-single` (GPU jobs) and
`general` (CPU jobs). Pass `-p`/`-A` to `sbatch`, set `SBATCH_PARTITION` / `SBATCH_ACCOUNT`, or edit
the headers.

| Experiment | Check / smoke test first | Full run |
|---|---|---|
| PRAD | — | `bash submit_all.sh` |
| BreastXenium | — | `bash submit_all.sh` |
| Slice_SEAAD | `sbatch run_smoke.sh` (log ends with `SMOKE_V11_OK`) | `bash submit_all.sh` |
| spatialLIBD LOSO | `bash submit_with_smoke.sh` (submits everything once the smoke test passes) | `bash submit_all.sh` |
| Donor_SEAAD | `bash check_env.sh`, then `bash submit_with_smoke_v11.sh` | `bash submit_all_v11.sh` |

Example:

```bash
source activate_env.sh
export DATA_ROOT=/path/to/PRAD
cd experiments/PRAD_QAOA_MetricsSpatial
"$PYTHON_BIN" -m unittest discover -s tests -t .
bash submit_all.sh
```

Smoke tests use a tiny subset (two sections or donors, a few epochs) only to check that every stage
runs; their metrics are not comparable with the paper.

### Running a single configuration

To check one configuration instead of the full grid (seed 42 in each case):

```bash
# PRAD: mid30 / celltypes / seed 42 — train → QUBO selection → QAOA
cd experiments/PRAD_QAOA_MetricsSpatial
T=$(sbatch --parsable --array=0 run_train_test.sh)
S=$(sbatch --parsable --array=0 --dependency=afterok:$T run_select_qubo.sh)
sbatch --array=0 --dependency=afterok:$S run_qaoa.sh

# BreastXenium: the three datasets at seed 42 (array tasks 0, 3, 6) → λ selection → QAOA
cd ../BreastXenium_QAOA_v2_metrics
T=$(sbatch --parsable --array=0,3,6 run_train.sh)
L=$(sbatch --parsable --array=0 --dependency=afterok:$T run_lambda.sh)
sbatch --array=0 --dependency=afterok:$L run_qaoa.sh

# Slice_SEAAD: seed 42, 10 % training cells, all sections
cd ../Slice_SEAAD
T=$(sbatch --parsable --array=0 run_train.sh)
L=$(sbatch --parsable --array=0 --dependency=afterok:$T run_lambda.sh)
sbatch --array=0 --dependency=afterok:$L run_qaoa.sh

# Donor_SEAAD: seed 42, train fraction 10 % only, all donors
cd ../Donor_SEAAD
export TRAIN_FRACTIONS=0.1
T=$(sbatch --parsable --array=0 run_train_v11.sh)
sbatch --array=0 --dependency=afterok:$T run_qaoa_v11.sh
unset TRAIN_FRACTIONS

# spatialLIBD: fold 0 (test section 151673), seed 42
cd ../spatialLIBD_LOSO_HVG3000
T=$(sbatch --parsable --array=0 run_train.sh)
sbatch --array=0 --dependency=afterok:$T run_qaoa.sh
```

`TRAIN_FRACTIONS` must be a prefix of `0.1,0.2,…,0.7`: the Donor run seeds once and then trains the
fractions in that order, so only a prefix reproduces the corresponding part of a full run.

Training resumes from finished sections and checkpoints. Move an old `results/` folder away before
a fresh run, otherwise finished sections are reused instead of recomputed.

## 4. Compare with the reference run

```bash
python -m spatiaq compare expected_results/<experiment> experiments/<experiment>/results \
    --pattern '*.csv' --atol 0.01 --report compare_<experiment>.csv
```

The summary line counts the files that agree (`OK`), differ (`DIFF`) or exist on one side only.
See [`expected_results/README.md`](expected_results/README.md) for the differences to expect.

### GPU non-determinism

The classifiers train on GPUs. Even with the same code and seed, cuDNN and atomic additions cause
floating-point differences of about 1e-6 that propagate into the QUBO/QAOA stage. The QUBO selection
and QAOA steps are deterministic NumPy computations on the CPU given the same input. To check the
package code exactly:

1. Copy the classifier outputs of an earlier run (e.g. `results/train/`) into a fresh `results/` folder and submit only
   the later stages (without `--dependency`), e.g. `sbatch --array=0 run_select_qubo.sh` for PRAD:
   - PRAD: `run_select_qubo.sh` → `run_qaoa.sh` → `run_collect.sh`
   - BreastXenium, Slice_SEAAD: `run_lambda.sh` → `run_qaoa.sh` → later steps
   - spatialLIBD: `run_qaoa.sh` → `run_collect.sh`
   - Donor_SEAAD: `run_qaoa_v11.sh` → `run_collect_v11.sh`

   The QUBO/QAOA outputs then match that earlier run exactly (apart from run-time columns).
2. Re-run everything from training. Expect small metric differences; where two λ values score almost
   the same in the QUBO selection, the selected λ can switch to its neighbour.
