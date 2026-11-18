import numpy as np
import torch
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    adjusted_rand_score, 
    normalized_mutual_info_score, 
    adjusted_mutual_info_score,
    fowlkes_mallows_score,
    completeness_score,
    homogeneity_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score
)
from sklearn.preprocessing import label_binarize


def to_dense_float32(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def get_spatial_neighbors(adata_subset, k=8, device="cpu", spatial_key="spatial"):
    coords = np.asarray(adata_subset.obsm[spatial_key], dtype=np.float32)
    if coords.shape[0] == 0:
        raise ValueError("adata_subset must contain at least one observation")

    n_neighbors = min(k + 1, coords.shape[0])
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(coords)
    _, indices = nbrs.kneighbors(coords)
    if n_neighbors < k + 1:
        pad_width = k + 1 - n_neighbors
        pad = indices[:, :1].repeat(pad_width, axis=1)
        indices = np.concatenate([indices, pad], axis=1)
    return torch.tensor(indices, dtype=torch.long).to(device)


def refine_label_knn(
    adata_subset,
    k=50,
    key='Layer_annotation_final',
    threshold=0.6,
    spatial_key="spatial",
):
    coords = np.asarray(adata_subset.obsm[spatial_key], dtype=np.float32)
    old_type = adata_subset.obs[key].values
    if k <= 0 or len(old_type) <= 1:
        return np.array(old_type)

    n_neighbors = min(k + 1, len(old_type))
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(coords)
    _, indices = nbrs.kneighbors(coords)

    new_type = []
    for i in range(len(old_type)):
        neigh_labels = old_type[indices[i][1:]]
        if len(neigh_labels) == 0:
            new_type.append(old_type[i])
            continue
        values, counts = np.unique(neigh_labels, return_counts=True)
        if counts.max() >= len(neigh_labels) * threshold:
            majority_label = values[np.argmax(counts)]
        else:
            majority_label = old_type[i]
        new_type.append(majority_label)
    return np.array(new_type)


from .metrics import compute_all_metrics  # noqa: E402,F401  (kept importable from utils)
