"""Donor-level split with the same relative-position mask across Sections."""

import numpy as np
import pandas as pd


def _axis(coords):
    coords = np.asarray(coords, dtype=np.float64)
    centered = coords - coords.mean(axis=0, keepdims=True)
    if len(coords) < 2 or np.allclose(centered, 0):
        return None
    _, values, vh = np.linalg.svd(centered, full_matrices=False)
    return None if not len(values) or values[0] < 1e-12 else vh[0]


def _relative_rank(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= 1:
        return np.full(len(values), 0.5)
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=np.float64)
    result[order] = np.arange(len(values), dtype=np.float64) / (len(values) - 1)
    return result


def donor_relative_split(section_data, test_fraction, test_side="low", minimum=1):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    if test_side not in {"low", "high"}:
        raise ValueError("test_side must be low or high")
    minimum = int(minimum)
    orientation = np.zeros((2, 2), dtype=np.float64)
    axes = {}
    prepared = []
    for item in section_data:
        section = str(item["section"])
        coords = np.asarray(item["coords"], dtype=np.float64)
        labels = np.asarray(item["labels"], dtype=object)
        if not len(labels):
            continue
        prepared.append((section, coords, labels))
        for label in pd.unique(labels):
            idx = np.flatnonzero(labels == label)
            axis = _axis(coords[idx])
            axes[(section, str(label))] = axis
            if axis is not None:
                orientation += np.outer(axis, axis)
    if not prepared:
        raise ValueError("donor has no labelled cells")
    if np.allclose(orientation, 0):
        donor_axis = _axis(np.concatenate([x[1] for x in prepared]))
        if donor_axis is None:
            donor_axis = np.array([1.0, 0.0])
    else:
        values, vectors = np.linalg.eigh(orientation)
        donor_axis = vectors[:, np.argmax(values)]
    dominant = int(np.argmax(np.abs(donor_axis)))
    if donor_axis[dominant] < 0:
        donor_axis = -donor_axis

    records, score_by_section = [], {}
    for section, coords, labels in prepared:
        scores = np.empty(len(labels), dtype=np.float64)
        global_rank = _relative_rank((coords - coords.mean(0)) @ donor_axis)
        for label in pd.unique(labels):
            idx = np.flatnonzero(labels == label)
            axis = axes[(section, str(label))]
            if axis is None:
                axis = donor_axis.copy()
            if np.dot(axis, donor_axis) < 0:
                axis = -axis
            relative = global_rank[idx] if len(idx) == 1 else _relative_rank(
                (coords[idx] - coords[idx].mean(0)) @ axis
            )
            scores[idx] = relative
            records.extend((str(label), section, int(i), float(v)) for i, v in zip(idx, relative))
        score_by_section[section] = scores

    table = pd.DataFrame(records, columns=["layer", "section", "local_index", "relative_position"])
    table["is_test"] = False
    for layer, block in table.groupby("layer", sort=True):
        if len(block) < 2 * minimum:
            raise ValueError(
                f"Donor layer {layer!r} has {len(block)} cells across all Sections; "
                f"at least {2 * minimum} are required"
            )
        n_test = min(max(int(round(len(block) * test_fraction)), minimum), len(block) - minimum)
        chosen = block.sort_values(
            ["relative_position", "section", "local_index"],
            ascending=[test_side == "low", True, True], kind="mergesort"
        ).index[:n_test]
        table.loc[chosen, "is_test"] = True

    # Keep each non-trivial Section evaluable when donor-level layer counts
    # permit it. Rare classes still only need to be present on both sides at
    # donor level, rather than separately in every Section.
    for section, block in table.groupby("section", sort=False):
        if len(block) < 2:
            continue
        if not block["is_test"].any():
            candidates = block.copy()
            candidates["remaining_train"] = candidates["layer"].map(
                table[~table["is_test"]].groupby("layer").size()
            )
            candidates = candidates[candidates["remaining_train"] > minimum]
            if not candidates.empty:
                chosen = candidates.sort_values(
                    "relative_position", ascending=test_side == "low", kind="mergesort"
                ).index[0]
                table.loc[chosen, "is_test"] = True
        current = table[table["section"] == section]
        if current["is_test"].all():
            candidates = current.copy()
            candidates["remaining_test"] = candidates["layer"].map(
                table[table["is_test"]].groupby("layer").size()
            )
            candidates = candidates[candidates["remaining_test"] > minimum]
            if not candidates.empty:
                chosen = candidates.sort_values(
                    "relative_position", ascending=test_side != "low", kind="mergesort"
                ).index[0]
                table.loc[chosen, "is_test"] = False

    splits = {}
    for section, _, labels in prepared:
        block = table[table.section == section]
        test = np.zeros(len(labels), dtype=bool)
        test[block.local_index.to_numpy(dtype=int)] = block.is_test.to_numpy(dtype=bool)
        splits[section] = {"train": ~test, "test": test, "relative_position": score_by_section[section]}
    layer_counts = {}
    for layer, block in table.groupby("layer", sort=True):
        key = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(layer))
        layer_counts[key] = {
            "layer": str(layer), "n_total": int(len(block)),
            "n_train": int((~block["is_test"]).sum()),
            "n_test": int(block["is_test"].sum()),
        }
    metadata = {
        "test_fraction": float(test_fraction),
        "actual_test_fraction": float(table["is_test"].mean()),
        "test_side": test_side,
        "donor_axis": donor_axis.tolist(),
        "split_unit": "donor",
        "relative_position": "within-Section/layer aligned rank",
        "layer_counts": layer_counts,
    }
    return splits, metadata
