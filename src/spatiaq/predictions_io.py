"""Read saved per-Section predictions of finished runs (no torch needed).

Every run directory <root>/<config>_seed<N>/test<XX>/ contains, per Section,
<prefix>_cell_results.csv (truth, split, axis score, raw / refined labels and
one probability column per class) and <prefix>_split_metadata.json (class ->
probability-column mapping).
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def discover_runs(roots, configs=None, seeds=None):
    """Yield (config, seed, run_dir) for <config>_seed<N> directories; first root wins."""
    seen = set()
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            print(f"warning: {root} does not exist; skipped")
            continue
        for run_dir in sorted(root.iterdir()):
            match = re.match(r"(.+)_seed(\d+)$", run_dir.name)
            if not (run_dir.is_dir() and match):
                continue
            config, seed = match.group(1), int(match.group(2))
            if configs and config not in configs:
                continue
            if seeds and seed not in seeds:
                continue
            if (config, seed) in seen:
                continue
            seen.add((config, seed))
            yield config, seed, run_dir


def read_run_config(run_dir):
    path = Path(run_dir) / "experiment_config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def ratio_dirs(run_dir, ratios=None):
    for directory in sorted(Path(run_dir).glob("test*")):
        if not directory.is_dir():
            continue
        tag = directory.name
        try:
            test_fraction = int(tag[4:]) / 100.0
        except ValueError:
            continue
        train_fraction = round(1.0 - test_fraction, 2)
        if ratios and not any(abs(train_fraction - r) < 1e-6 for r in ratios):
            continue
        yield tag, train_fraction, directory


def iter_sections(ratio_dir, label_key="Layer annotation"):
    """Yield dicts with the predictions of every finished Section of one ratio."""
    ratio_dir = Path(ratio_dir)
    tag = ratio_dir.name
    for cells_path in sorted(ratio_dir.glob("*_cell_results.csv")):
        prefix = cells_path.name[: -len("_cell_results.csv")]
        meta_path = ratio_dir / f"{prefix}_split_metadata.json"
        complete_path = ratio_dir / f"{prefix}_complete.json"
        if not (meta_path.exists() and complete_path.exists()):
            continue
        meta = json.loads(meta_path.read_text())
        mapping = meta.get("probability_columns", {})
        if not mapping:
            continue
        section = json.loads(complete_path.read_text()).get("section", prefix)
        frame = pd.read_csv(cells_path, index_col=0, keep_default_na=False, na_values=[""])
        classes = list(mapping.keys())
        probabilities = frame[[mapping[c] for c in classes]].to_numpy(dtype=np.float64)
        probabilities = np.nan_to_num(probabilities, nan=0.0)
        totals = probabilities.sum(axis=1, keepdims=True)
        probabilities = np.where(totals > 0, probabilities / np.maximum(totals, 1e-12), 1.0 / len(classes))
        truth = frame[label_key].astype(object).where(frame[label_key].notna(), None).to_numpy()
        yield {
            "section": section,
            "prefix": prefix,
            "tag": tag,
            "cells": frame.index.astype(str).to_numpy(),
            "classes": classes,
            "probabilities": probabilities,
            "truth": truth,
            "split": frame[f"Layer_split_{tag}"].astype(str).to_numpy(),
            "axis_score": pd.to_numeric(frame.get(f"Layer_axis_score_{tag}"), errors="coerce").to_numpy()
            if f"Layer_axis_score_{tag}" in frame else np.full(len(frame), np.nan),
            "raw": frame[f"Layer_prediction_{tag}_final"].astype(str).to_numpy(),
            "refined": frame[f"Layer_prediction_{tag}_refined"].astype(str).to_numpy(),
        }


def read_qaoa_labels(path, cells=None):
    """Final QAOA layer per cell (index = cell id as STRING).

    Cell ids such as SEA-AD's are numeric; plain read_csv would turn them into integers and every
    lookup by the (string) cell id would give NaN.  With `cells`, the labels are returned in that order
    and a missing cell is an error.
    """
    labels = pd.read_csv(path, dtype={"cell": str, "qaoa": str}, keep_default_na=False).set_index("cell")["qaoa"]
    if cells is None:
        return labels
    out = labels.reindex(pd.Index(np.asarray(cells).astype(str)))
    if out.isna().any():
        raise ValueError(f"{path}: {int(out.isna().sum())} of {len(out)} cells have no QAOA label")
    return out


def ordinal_ranks(classes, ordinal_order):
    """Rank of each class in the shallow-to-deep order; unknown classes get NaN."""
    order = {str(label): i for i, label in enumerate(ordinal_order)}
    return np.array([order.get(str(c), np.nan) for c in classes], dtype=float)


def macro_f1(y_true, y_pred):
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else np.nan
