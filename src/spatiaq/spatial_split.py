"""Layer-aware, spatially contiguous train/test splitting."""

import numpy as np
import pandas as pd


def _principal_axis(coords):
    centered = coords - coords.mean(axis=0, keepdims=True)
    if len(coords) < 2 or np.allclose(centered, 0):
        return None
    _, singular_values, vh = np.linalg.svd(centered, full_matrices=False)
    if len(singular_values) == 0 or singular_values[0] < 1e-12:
        return None
    return vh[0]


def layer_aware_axis_split(
    coords,
    labels,
    test_fraction,
    test_side="low",
    min_cells_per_split=1,
):
    """Split every layer along its aligned principal axis.

    Each layer is projected onto its own long axis. Axis signs are aligned to the
    consensus direction across layers, after which a contiguous lower or upper quantile is
    assigned to test. Splitting layers independently guarantees that every valid
    layer occurs in both subsets while retaining a coherent spatial boundary.
    """
    coords = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(labels, dtype=object)
    if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) != len(labels):
        raise ValueError("coords must have shape (n, 2) and match labels")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    if test_side not in {"low", "high"}:
        raise ValueError("test_side must be 'low' or 'high'")

    min_cells = int(min_cells_per_split)
    if min_cells < 1:
        raise ValueError("min_cells_per_split must be at least 1")

    unique_labels = pd.unique(labels)
    raw_axes = {}
    orientation = np.zeros((2, 2), dtype=np.float64)
    for label in unique_labels:
        idx = np.flatnonzero(labels == label)
        if len(idx) < 2 * min_cells:
            raise ValueError(
                f"Layer {label!r} has {len(idx)} cells; at least {2 * min_cells} "
                "are needed to place it in both train and test."
            )
        axis = _principal_axis(coords[idx])
        raw_axes[label] = axis
        if axis is not None:
            # The outer product removes PCA's arbitrary sign. Giving every layer
            # equal weight prevents a large layer from defining the direction.
            orientation += np.outer(axis, axis)

    if np.allclose(orientation, 0):
        global_axis = _principal_axis(coords)
        if global_axis is None:
            global_axis = np.array([1.0, 0.0])
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(orientation)
        global_axis = eigenvectors[:, np.argmax(eigenvalues)]
    # Make runs/platforms deterministic despite the arbitrary eigenvector sign.
    dominant = int(np.argmax(np.abs(global_axis)))
    if global_axis[dominant] < 0:
        global_axis = -global_axis

    is_test = np.zeros(len(labels), dtype=bool)
    rows = []
    layer_axes = {}
    layer_scores = np.empty(len(labels), dtype=np.float64)

    for label in unique_labels:
        idx = np.flatnonzero(labels == label)
        n = len(idx)
        axis = raw_axes[label]
        if axis is None:
            axis = global_axis.copy()
        if np.dot(axis, global_axis) < 0:
            axis = -axis
        layer_axes[str(label)] = axis.tolist()

        scores = (coords[idx] - coords[idx].mean(axis=0)) @ axis
        layer_scores[idx] = scores
        # Stable sorting makes boundary ties reproducible.
        order = idx[np.argsort(scores, kind="mergesort")]
        n_test = int(round(n * test_fraction))
        n_test = min(max(n_test, min_cells), n - min_cells)
        chosen = order[:n_test] if test_side == "low" else order[-n_test:]
        is_test[chosen] = True
        rows.append(
            {
                "layer": label,
                "n_total": n,
                "n_train": n - n_test,
                "n_test": n_test,
                "actual_test_fraction": n_test / n,
                "boundary_score": float(
                    np.max(scores[np.isin(idx, chosen)])
                    if test_side == "low"
                    else np.min(scores[np.isin(idx, chosen)])
                ),
            }
        )

    metadata = {
        "requested_test_fraction": float(test_fraction),
        "actual_test_fraction": float(is_test.mean()),
        "test_side": test_side,
        "global_axis": global_axis.tolist(),
        "layer_axes": layer_axes,
    }
    return ~is_test, is_test, layer_scores, pd.DataFrame(rows), metadata
