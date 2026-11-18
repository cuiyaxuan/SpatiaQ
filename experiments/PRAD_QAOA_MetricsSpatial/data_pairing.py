"""Safe training-subset/full pairing helpers without model dependencies."""

import numpy as np
import pandas as pd


def spatial_coordinates(adata, spatial_key):
    if spatial_key in adata.obsm:
        coords = np.asarray(adata.obsm[spatial_key])
    elif {"x_centroid", "y_centroid"}.issubset(adata.obs.columns):
        coords = adata.obs[["x_centroid", "y_centroid"]].to_numpy()
        adata.obsm[spatial_key] = coords
    elif {"x", "y"}.issubset(adata.obs.columns):
        coords = adata.obs[["x", "y"]].to_numpy()
        adata.obsm[spatial_key] = coords
    elif {"X_coord", "Y_coord"}.issubset(adata.obs.columns):
        coords = adata.obs[["X_coord", "Y_coord"]].to_numpy()
        adata.obsm[spatial_key] = coords
    else:
        raise KeyError(
            f"No coordinates found: expected obsm[{spatial_key!r}], "
            "obs['x_centroid','y_centroid'], obs['x','y'], or "
            "obs['X_coord','Y_coord']"
        )
    if coords.ndim != 2 or coords.shape[1] < 2 or not np.isfinite(coords[:, :2]).all():
        raise ValueError("Spatial coordinates must be a finite n_cells x >=2 matrix")
    return coords[:, :2]


def _unique_string_values(adata, key):
    if key == "obs_names":
        values = adata.obs_names.astype(str).to_numpy()
    else:
        if key not in adata.obs:
            raise KeyError(f"obs does not contain cell id key {key!r}")
        values = adata.obs[key].astype(str).to_numpy()
    if pd.Index(values).has_duplicates:
        raise ValueError(f"Cell identifiers in {key!r} are not unique")
    return values


def overlap_mask(train, full, mode="auto", cell_id_key=None, spatial_key="spatial", decimals=6):
    """Return a full-file mask selecting training cells and auditable metadata."""
    requested = mode
    if cell_id_key:
        train_ids = _unique_string_values(train, cell_id_key)
        full_ids = _unique_string_values(full, cell_id_key)
        mask = np.isin(full_ids, train_ids)
        missing = int(len(set(train_ids) - set(full_ids)))
        method = f"obs:{cell_id_key}"
    else:
        train_ids = _unique_string_values(train, "obs_names")
        full_ids = _unique_string_values(full, "obs_names")
        mask = np.isin(full_ids, train_ids)
        missing = int(len(set(train_ids) - set(full_ids)))
        method = "obs_names"

        if mode == "spatial" or (mode == "auto" and missing):
            train_xy = np.round(spatial_coordinates(train, spatial_key), decimals=decimals)
            full_xy = np.round(spatial_coordinates(full, spatial_key), decimals=decimals)
            train_keys = [tuple(row) for row in train_xy]
            full_keys = [tuple(row) for row in full_xy]
            if len(set(train_keys)) != len(train_keys):
                raise ValueError("training spatial coordinates are not unique; use --cell-id-key")
            if len(set(full_keys)) != len(full_keys):
                raise ValueError("full spatial coordinates are not unique; use --cell-id-key")
            train_set, full_set = set(train_keys), set(full_keys)
            mask = np.fromiter((key in train_set for key in full_keys), dtype=bool, count=len(full_keys))
            missing = len(train_set - full_set)
            method = f"spatial_round_{decimals}dp"
        elif mode == "obs_names" and missing:
            raise ValueError(f"{missing} training obs_names are absent from full")

    matched = int(mask.sum())
    if missing or matched != train.n_obs:
        raise ValueError(
            f"Unsafe training/full match using {method}: train={train.n_obs}, "
            f"matched_full={matched}, missing_train={missing}. "
            "Provide a unique --cell-id-key or inspect the coordinates."
        )
    if matched == full.n_obs:
        raise ValueError("Removing the training subset would leave no test cells")
    return mask, {
        "requested_overlap_mode": requested,
        "overlap_method": method,
        "n_train_subset": int(train.n_obs),
        "n_full": int(full.n_obs),
        "n_removed_from_full": matched,
        "n_test_full_minus_train": int(full.n_obs - matched),
    }


def align_vars(train, test):
    train_names = train.var_names.astype(str).to_numpy()
    test_names = test.var_names.astype(str).to_numpy()
    if np.array_equal(train_names, test_names):
        return train, test, "identical_order"
    if pd.Index(train_names).has_duplicates or pd.Index(test_names).has_duplicates:
        raise ValueError("var_names differ and are not unique, so genes cannot be safely aligned")
    if set(train_names) != set(test_names):
        missing = sorted(set(train_names) - set(test_names))[:10]
        extra = sorted(set(test_names) - set(train_names))[:10]
        raise ValueError(f"training/full gene sets differ; missing={missing}, extra={extra}")
    return train, test[:, train_names].copy(), "reordered_full_to_train"
