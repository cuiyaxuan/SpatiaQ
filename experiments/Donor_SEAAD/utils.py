import json
import os
import random
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score
from sklearn.neighbors import NearestNeighbors


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_name(value):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(value))


def train_tag(train_fraction):
    return f"train{int(round(100 * train_fraction)):02d}"


def dense_float32(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def local_neighbors(coords, k):
    coords = np.asarray(coords, dtype=np.float32)
    count = min(k + 1, len(coords))
    index = NearestNeighbors(n_neighbors=count).fit(coords).kneighbors(coords, return_distance=False)
    if count < k + 1:
        index = np.concatenate([index, np.repeat(index[:, :1], k + 1 - count, axis=1)], axis=1)
    return index


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else np.nan,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else np.nan,
        "ari": float(adjusted_rand_score(y_true, y_pred)) if len(y_true) else np.nan,
    }


def _unique_temp_path(path):
    """Return a same-directory temp path safe for concurrent Slurm workers."""
    path = Path(path)
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def atomic_json(value, path):
    path = Path(path)
    temp = _unique_temp_path(path)
    try:
        temp.write_text(json.dumps(value, indent=2, allow_nan=True))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_csv(frame, path):
    path = Path(path)
    temp = _unique_temp_path(path)
    try:
        frame.to_csv(temp, index=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_torch(value, path):
    import torch

    path = Path(path)
    temp = _unique_temp_path(path)
    try:
        torch.save(value, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_h5ad(adata, path, compression="gzip"):
    path = Path(path)
    temp = _unique_temp_path(path)
    try:
        adata.write_h5ad(temp, compression=compression)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
