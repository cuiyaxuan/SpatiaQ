"""Strict donor-internal leave-one-section-out data loading and preprocessing."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


PROJECT_KEY = "QuantumReuploadST_spatialLIBD_LOSO_HVG3000"
ROLE_KEY = "loso_role"
ORIGINAL_DIAG_KEY = "loso_in_original_diag10"
MISSING_LABEL_STRINGS = {
    "", "nan", "na", "none", "null", "unknown", "unlabeled", "unassigned"
}


def load_donor_map(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or not value:
        raise ValueError("donor_map.json must contain a non-empty object")
    seen, result = set(), {}
    for donor, sections in value.items():
        clean = [str(item) for item in sections]
        if len(clean) < 2:
            raise ValueError(f"donor {donor!r} needs at least two sections for LOSO")
        duplicate = seen.intersection(clean)
        if duplicate:
            raise ValueError(f"sections assigned to multiple donors: {sorted(duplicate)}")
        seen.update(clean)
        result[str(donor)] = clean
    return result


def fold_id(donor, test_section):
    return f"{donor}__test_{test_section}"


def all_folds(mapping):
    result = []
    for donor, sections in mapping.items():
        for test_section in sections:
            result.append({
                "fold_index": len(result),
                "fold_id": fold_id(donor, test_section),
                "donor": donor,
                "test_section": test_section,
                "train_sections": [item for item in sections if item != test_section],
            })
    return result


def clean_labels(values):
    raw = pd.Series(values, dtype=object)
    missing = raw.isna()
    text = raw.astype(str).str.strip()
    missing |= text.str.lower().isin(MISSING_LABEL_STRINGS)
    result = text.astype(object)
    result[missing] = None
    return result.to_numpy(dtype=object)


def validate_adata(adata, path, label_key, spatial_key):
    if label_key not in adata.obs:
        raise KeyError(f"{path}: adata.obs lacks {label_key!r}")
    if spatial_key not in adata.obsm:
        raise KeyError(f"{path}: adata.obsm lacks {spatial_key!r}")
    coords = np.asarray(adata.obsm[spatial_key])
    if coords.ndim != 2 or coords.shape[0] != adata.n_obs or coords.shape[1] < 2:
        raise ValueError(f"{path}: invalid obsm[{spatial_key!r}] shape {coords.shape}")


def match_diag_to_full(full, diag, spatial_key="spatial", decimals=6):
    if full.obs_names.is_unique and diag.obs_names.is_unique:
        index = full.obs_names.get_indexer(diag.obs_names)
        if np.all(index >= 0):
            return index.astype(np.int64), "obs_names"
    full_coords = np.round(np.asarray(full.obsm[spatial_key])[:, :2], decimals)
    diag_coords = np.round(np.asarray(diag.obsm[spatial_key])[:, :2], decimals)
    lookup = {}
    for index, value in enumerate(map(tuple, full_coords)):
        if value in lookup:
            raise ValueError(f"full slice contains duplicate spatial coordinate {value}")
        lookup[value] = index
    missing = [value for value in map(tuple, diag_coords) if value not in lookup]
    if missing:
        raise ValueError(
            f"diag10 is not a subset of full slice: {len(missing)} coordinates missing"
        )
    return np.asarray([lookup[value] for value in map(tuple, diag_coords)]), "spatial"


def _read(path, label_key, spatial_key):
    if not path.is_file():
        raise FileNotFoundError(path)
    value = ad.read_h5ad(path)
    validate_adata(value, path, label_key, spatial_key)
    value.obs[label_key] = pd.Categorical(clean_labels(value.obs[label_key]))
    return value


def load_fold(cfg, fold_index, include_test=True):
    mapping = load_donor_map(cfg.donor_map_path)
    folds = all_folds(mapping)
    if fold_index < 0 or fold_index >= len(folds):
        raise IndexError(f"fold index {fold_index} outside 0..{len(folds)-1}")
    info = dict(folds[fold_index])
    data_dir = Path(cfg.data_dir)
    donor = info["donor"]
    train_values, train_keys = [], []
    reference_vars = None
    # A dictionary-of-dictionaries is stable under AnnData's HDF5 serializer;
    # a list of dictionaries is not supported consistently across anndata versions.
    train_manifest = {}
    for section in info["train_sections"]:
        path = data_dir / f"{section}_diag10.h5ad"
        value = _read(path, cfg.label_key, cfg.spatial_key)
        if reference_vars is None:
            reference_vars = value.var_names.copy()
        elif not reference_vars.equals(value.var_names):
            raise ValueError(f"{section}: training diag10 gene order differs")
        value.obs[cfg.section_key] = str(section)
        value.obs[cfg.donor_key] = str(donor)
        train_values.append(value)
        train_keys.append(str(section))
        train_manifest[str(section)] = {
            "section": str(section), "path": str(path.resolve()),
            "n_spots": int(value.n_obs),
            "n_labelled": int(value.obs[cfg.label_key].notna().sum()),
        }
    training = ad.concat(
        train_values, axis=0, join="inner", merge="same", uns_merge=None,
        keys=train_keys, index_unique="::",
    )
    training.obs[cfg.section_key] = pd.Categorical(training.obs[cfg.section_key])
    training.obs[cfg.donor_key] = pd.Categorical(training.obs[cfg.donor_key])

    info.update({
        "n_train_partial_spots": int(training.n_obs),
        "n_train_partial_labelled": int(training.obs[cfg.label_key].notna().sum()),
        "training_files": train_manifest,
    })
    if not include_test:
        return training, None, info
    test, info = load_test_for_fold(cfg, info, reference_vars)
    return training, test, info


def load_test_for_fold(cfg, fold_info, reference_vars):
    """Load the held-out full/diag pair only after model fitting has completed."""
    info = dict(fold_info)
    data_dir = Path(cfg.data_dir)
    donor = info["donor"]
    test_section = info["test_section"]
    full_path = data_dir / f"{test_section}.h5ad"
    original_diag_path = data_dir / f"{test_section}_diag10.h5ad"
    test = _read(full_path, cfg.label_key, cfg.spatial_key)
    original_diag = _read(original_diag_path, cfg.label_key, cfg.spatial_key)
    if not reference_vars.equals(test.var_names) or not reference_vars.equals(original_diag.var_names):
        raise ValueError(f"{test_section}: test/full gene order differs from training")
    positions, method = match_diag_to_full(test, original_diag, cfg.spatial_key)
    original_mask = np.zeros(test.n_obs, dtype=bool)
    original_mask[positions] = True
    test.obs[cfg.section_key] = str(test_section)
    test.obs[cfg.donor_key] = str(donor)
    test.obs[ORIGINAL_DIAG_KEY] = original_mask
    test.obs[ROLE_KEY] = pd.Categorical(
        np.full(test.n_obs, "test", dtype=object), categories=["test"]
    )
    info.update({
        "test_full_path": str(full_path.resolve()),
        "test_original_diag10_path": str(original_diag_path.resolve()),
        "original_diag10_match_method": method,
        "n_test_full": int(test.n_obs),
        "n_test_labelled_full": int(test.obs[cfg.label_key].notna().sum()),
        "n_test_original_diag10": int(original_mask.sum()),
        "n_test_labelled_outside_original_diag10": int(
            (test.obs[cfg.label_key].notna().to_numpy() & ~original_mask).sum()
        ),
    })
    return test, info


def assign_calibration_roles(adata, label_key, section_key, fraction, seed, fold_index):
    if not 0.0 < fraction < 0.5:
        raise ValueError("calibration_fraction must be between 0 and 0.5")
    labels = adata.obs[label_key].astype(object).to_numpy()
    sections = adata.obs[section_key].astype(str).to_numpy()
    role = np.full(adata.n_obs, "unlabeled", dtype=object)
    labelled = pd.notna(labels)
    role[labelled] = "fit"
    rng = np.random.default_rng([int(seed), int(fold_index), 1701])
    for section in sorted(set(sections)):
        local_labels = sorted({str(x) for x in labels[(sections == section) & labelled]})
        for label in local_labels:
            positions = np.flatnonzero(
                (sections == section) & labelled & (labels.astype(str) == label)
            )
            if len(positions) < 2:
                continue
            n_calibration = min(len(positions) - 1, max(1, int(round(len(positions) * fraction))))
            selected = rng.choice(positions, size=n_calibration, replace=False)
            role[selected] = "calibration"
    adata.obs[ROLE_KEY] = pd.Categorical(
        role, categories=["fit", "calibration", "unlabeled"]
    )
    return role


def ordered_classes(values, preferred):
    present = {str(item) for item in values if pd.notna(item)}
    result = [item for item in preferred if item in present]
    result.extend(sorted(present - set(result)))
    return result


def _normalised_sparse(matrix, row_totals, target_sum):
    value = sparse.csr_matrix(matrix, dtype=np.float32, copy=True)
    scale = np.divide(
        float(target_sum), row_totals,
        out=np.zeros_like(row_totals, dtype=np.float64), where=row_totals > 0,
    )
    value = value.multiply(scale[:, None]).tocsr()
    value.data = np.log1p(value.data)
    return value


def select_hvg(adata, spot_mask, n_top, mode="log1p_cpm", target_sum=10000.0):
    spot_mask = np.asarray(spot_mask, dtype=bool)
    if not spot_mask.any():
        raise ValueError("HVG source set is empty")
    if n_top <= 0 or n_top >= adata.n_vars:
        return np.arange(adata.n_vars, dtype=np.int64)
    matrix = adata.X[spot_mask]
    if mode == "log1p_cpm":
        totals = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
        matrix = _normalised_sparse(matrix, totals, target_sum)
    elif mode == "as_is":
        matrix = sparse.csr_matrix(matrix, dtype=np.float32)
    else:
        raise ValueError("expression_mode must be 'log1p_cpm' or 'as_is'")
    mean = np.asarray(matrix.mean(axis=0)).ravel()
    mean_square = np.asarray(matrix.power(2).mean(axis=0)).ravel()
    variance = np.maximum(mean_square - np.square(mean), 0.0)
    order = np.lexsort((np.arange(len(variance)), -variance))
    return np.sort(order[: int(n_top)]).astype(np.int64)


def transform_expression(adata, gene_index, mode="log1p_cpm", target_sum=10000.0):
    gene_index = np.asarray(gene_index, dtype=np.int64)
    selected = adata.X[:, gene_index]
    if mode == "log1p_cpm":
        totals = np.asarray(adata.X.sum(axis=1)).ravel().astype(np.float64)
        selected = _normalised_sparse(selected, totals, target_sum)
    elif mode == "as_is":
        selected = sparse.csr_matrix(selected, dtype=np.float32)
    else:
        raise ValueError("expression_mode must be 'log1p_cpm' or 'as_is'")
    return selected.toarray().astype(np.float32, copy=False)
