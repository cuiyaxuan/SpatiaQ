"""Shared, auditable I/O for the PRAD classifier -> QUBO -> QAOA pipeline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


TRAINING_SUBSETS = ("mid30", "annotation_covered_roi5_subset")
LABEL_KEYS = ("celltypes", "cellsubtypes", "region_annotation")
SEEDS = (42, 43, 44)


def experiment_from_task(task_id):
    task_id = int(task_id)
    if task_id < 0 or task_id >= len(TRAINING_SUBSETS) * len(LABEL_KEYS) * len(SEEDS):
        raise ValueError("task id must be 0-17")
    subset_index = task_id // 9
    label_index = (task_id % 9) // 3
    seed_index = task_id % 3
    return TRAINING_SUBSETS[subset_index], LABEL_KEYS[label_index], SEEDS[seed_index]


def experiment_dir(root, subset, label_key, seed):
    return Path(root) / subset / label_key / f"seed{int(seed)}"


def load_classifier_result(root, subset, label_key, seed):
    directory = experiment_dir(root, subset, label_key, seed)
    metadata_path = directory / "run_metadata.json"
    predictions_path = directory / "test_predictions.csv.gz"
    complete_path = directory / "complete.json"
    for path in (metadata_path, predictions_path, complete_path):
        if not path.exists():
            raise FileNotFoundError(f"required classifier artifact is missing: {path}")
    metadata = json.loads(metadata_path.read_text())
    classes = [str(value) for value in metadata["classes_train"]]
    frame = pd.read_csv(predictions_path, keep_default_na=False, na_values=[""])
    probability_columns = [f"probability_{label}" for label in classes]
    missing = [column for column in probability_columns if column not in frame]
    if missing:
        raise KeyError(f"classifier probabilities are missing columns: {missing}")
    probabilities = frame[probability_columns].to_numpy(dtype=np.float64)
    totals = probabilities.sum(axis=1, keepdims=True)
    if not np.isfinite(probabilities).all() or np.any(totals <= 0):
        raise ValueError("classifier probabilities must be finite with positive row sums")
    probabilities /= totals
    return directory, metadata, frame, classes, probabilities


def coordinates_for_cells(adata_path, cells, spatial_key="spatial"):
    import anndata

    adata = anndata.read_h5ad(adata_path, backed="r")
    positions = adata.obs_names.astype(str).get_indexer(pd.Index(cells, dtype=str))
    if np.any(positions < 0):
        missing = np.asarray(cells, dtype=str)[positions < 0][:10].tolist()
        raise KeyError(f"prediction cells are absent from full h5ad: {missing}")
    if spatial_key in adata.obsm:
        coordinates = np.asarray(adata.obsm[spatial_key])[positions, :2]
    elif {"X_coord", "Y_coord"}.issubset(adata.obs.columns):
        coordinates = adata.obs.iloc[positions][["X_coord", "Y_coord"]].to_numpy()
    else:
        raise KeyError(f"no obsm[{spatial_key!r}] or obs X_coord/Y_coord")
    if not np.isfinite(coordinates).all():
        raise ValueError("spatial coordinates contain non-finite values")
    return coordinates.astype(np.float64), adata


def resolve_order(adata, label_key, classes, order_file="label_orders.json"):
    configured = {}
    path = Path(order_file)
    if path.exists():
        configured = json.loads(path.read_text())
    order = [str(value) for value in configured.get(label_key, [])]
    source = f"explicit:{path}" if order else None
    if not order:
        series = adata.obs[label_key]
        if isinstance(series.dtype, pd.CategoricalDtype):
            order = [str(value) for value in series.cat.categories]
            source = "AnnData categorical categories"
        else:
            order = sorted(series.dropna().astype(str).unique().tolist())
            source = "lexical fallback"
    missing = sorted(set(map(str, classes)) - set(order))
    if missing:
        raise ValueError(f"label order for {label_key!r} is missing classifier classes: {missing}")
    if len(order) != len(set(order)):
        raise ValueError(f"label order for {label_key!r} contains duplicates")
    return order, source


def calibration_mask(truth, seed, fraction=0.2):
    """Deterministic class-stratified calibration subset; all other rows are evaluation."""
    truth = np.asarray(truth, dtype=str)
    rng = np.random.default_rng(int(seed) + 173)
    selected = np.zeros(len(truth), dtype=bool)
    for label in sorted(set(truth)):
        positions = np.flatnonzero(truth == label)
        if len(positions) < 2:
            continue
        count = min(len(positions) - 1, max(1, int(round(len(positions) * fraction))))
        selected[rng.permutation(positions)[:count]] = True
    if not selected.any() or selected.all():
        raise ValueError("unable to create non-empty calibration and evaluation subsets")
    return selected

