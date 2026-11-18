import json
import os
import random
import uuid
from pathlib import Path

import numpy as np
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


def local_neighbors(coords, k):
    coords = np.asarray(coords, dtype=np.float32)
    count = min(int(k) + 1, len(coords))
    if count < 1:
        raise ValueError("cannot construct neighbors for an empty Section")
    index = NearestNeighbors(n_neighbors=count).fit(coords).kneighbors(
        coords, return_distance=False
    )
    if count < k + 1:
        index = np.concatenate(
            [index, np.repeat(index[:, :1], k + 1 - count, axis=1)], axis=1
        )
    return index


def _temp_path(path):
    path = Path(path)
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def atomic_json(value, path):
    path = Path(path)
    temp = _temp_path(path)
    try:
        temp.write_text(json.dumps(value, indent=2, allow_nan=True))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_csv(frame, path):
    path = Path(path)
    temp = _temp_path(path)
    try:
        frame.to_csv(temp, index=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_csv_gzip(frame, path):
    path = Path(path)
    temp = _temp_path(path)
    try:
        frame.to_csv(temp, index=False, compression="gzip")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_torch(value, path):
    import torch

    path = Path(path)
    temp = _temp_path(path)
    try:
        torch.save(value, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_h5ad(adata, path, compression="gzip"):
    path = Path(path)
    temp = _temp_path(path)
    try:
        adata.write_h5ad(temp, compression=compression)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
