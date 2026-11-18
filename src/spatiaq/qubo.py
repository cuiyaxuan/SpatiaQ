"""Ordinal QUBO of the spatial smoothing step and the exact QAOA simulator.

Energy of a labelling l of one Section (k-nearest-neighbour graph, k = 50):

    E(l) = sum_i U[i, l_i] + lam * sum_{i~j} W[l_i, l_j],   U = -log p(classifier),
    W = 0 (same layer), 1 (adjacent layers), w2 (two or more layers apart).

  anneal()       classical simulated annealing - used ONLY to choose (lam, w2) across donors
  patch_costs()  energies of all labellings of a block of cells (the QAOA sub-problem)
  qaoa_state()   exact QAOA state in the valid (one-hot) subspace with the ordinal path mixer
"""

import numpy as np
import pandas as pd

from .predictions_io import macro_f1, ordinal_ranks

DEFAULT_ORDER = ("L1", "L2", "L2/3", "L3", "L4", "L5", "L6", "WM")


def ordinal_penalty(classes, order, w1=1.0, w2=3.0):
    ranks = ordinal_ranks(classes, order)
    diff = np.abs(ranks[:, None] - ranks[None, :])
    weights = np.where(diff == 0, 0.0, np.where(diff == 1, w1, w2))
    weights[np.isnan(diff)] = w2  # non-ordinal classes: treat as far apart
    np.fill_diagonal(weights, 0.0)
    return weights


def knn_graph(coords, k):
    from scipy.sparse import csr_matrix
    from sklearn.neighbors import NearestNeighbors

    n = len(coords)
    k = min(k, n - 1)
    if k < 1:
        return csr_matrix((n, n))
    index = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(coords, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(n), k)
    graph = csr_matrix((np.ones(len(rows)), (rows, index.ravel())), shape=(n, n))
    graph = ((graph + graph.T) > 0).astype(np.float64)
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph.tocsr()


def energy(unary, graph, weights, lam, labels):
    onehot = np.eye(unary.shape[1])[labels]
    field = graph @ onehot
    pair = 0.5 * np.sum(field * weights[labels])
    return float(unary[np.arange(len(labels)), labels].sum() + lam * pair)


def anneal(unary, graph, weights, lam, sweeps=40, t_start=2.0, t_end=0.02, blocks=16, seed=0, greedy=False):
    """Block Gibbs annealing over one-hot assignments, finished by greedy descent."""
    rng = np.random.default_rng(seed)
    n, n_classes = unary.shape
    eye = np.eye(n_classes)
    labels = unary.argmin(axis=1)
    field = np.asarray(graph @ eye[labels])
    temperatures = [0.0] * sweeps if greedy else list(
        t_start * (t_end / t_start) ** (np.arange(sweeps) / max(1, sweeps - 1)))
    temperatures += [0.0] * 10  # greedy polishing
    graph_csc = graph.tocsc()
    for temperature in temperatures:
        changed_total = 0
        for block in np.array_split(rng.permutation(n), blocks):
            local = unary[block] + lam * field[block] @ weights
            if temperature > 0:
                logits = -(local - local.min(axis=1, keepdims=True)) / temperature
                prob = np.exp(logits)
                prob /= prob.sum(axis=1, keepdims=True)
                new = (prob.cumsum(axis=1) > rng.random((len(block), 1))).argmax(axis=1)
            else:
                new = local.argmin(axis=1)
            moved = new != labels[block]
            if not moved.any():
                continue
            cells = block[moved]
            delta = eye[new[moved]] - eye[labels[cells]]
            field += np.asarray(graph_csc[:, cells] @ delta)
            labels[cells] = new[moved]
            changed_total += int(moved.sum())
        if temperature == 0.0 and changed_total == 0:
            break
    return labels


def section_coordinates(adata, cfg, section, cells):
    sub = adata[np.asarray(adata.obs[cfg.get("section_key", "Section")] == section)]
    position = pd.Series(np.arange(sub.n_obs), index=sub.obs_names.astype(str))
    order = position.reindex(cells).to_numpy()
    if np.isnan(order.astype(float)).any():
        raise RuntimeError(f"cells of {section} not found in the h5ad")
    coords = np.asarray(sub.obsm[cfg.get("spatial_key", "spatial")])[order.astype(int)]
    donor_key = cfg.get("donor_key", "Donor ID")
    donor = str(sub.obs[donor_key].iloc[0]) if donor_key in sub.obs else "NA"
    return coords, donor


def score(truth, pred, ranks_of):
    from sklearn.metrics import adjusted_rand_score

    correct = int(np.sum(truth == pred))
    distance = np.abs(np.array([ranks_of.get(str(p), np.nan) for p in pred])
                      - np.array([ranks_of.get(str(t), np.nan) for t in truth]))
    return {
        "n_test": int(len(truth)), "n_correct": correct, "accuracy": correct / max(1, len(truth)),
        "macro_f1": macro_f1(truth, pred), "ari": float(adjusted_rand_score(truth, pred)),
        "cross_layer_error_rate": float(np.nanmean(distance >= 2)) if len(truth) else np.nan,
    }


def patch_costs(cells, unary, graph, weights, lam, context):
    """Energy of every labelling of the patch cells (array of shape (C,)*m)."""
    m, n_classes = len(cells), unary.shape[1]
    inside = {c: i for i, c in enumerate(cells)}
    costs = np.zeros((n_classes,) * m)
    for i, cell in enumerate(cells):
        local = unary[cell].copy()
        neighbours = graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]]
        for j in neighbours:
            if j not in inside:
                local = local + lam * weights[:, context[j]]
        shape = [1] * m
        shape[i] = n_classes
        costs = costs + local.reshape(shape)
    for i, a in enumerate(cells):
        neighbours = graph.indices[graph.indptr[a]:graph.indptr[a + 1]]
        for b in neighbours:
            j = inside.get(b)
            if j is None or j <= i:
                continue
            shape = [1] * m
            shape[i], shape[j] = n_classes, n_classes
            pair = weights if i < j else weights.T
            costs = costs + lam * pair.reshape(shape)
    return costs


def path_mixer(classes, order):
    ranks = ordinal_ranks(classes, order)
    order_index = np.argsort(np.where(np.isnan(ranks), 1e9, ranks), kind="mergesort")
    hop = np.zeros((len(classes), len(classes)))
    for a, b in zip(order_index[:-1], order_index[1:]):
        hop[a, b] = hop[b, a] = 1.0
    eigenvalues, eigenvectors = np.linalg.eigh(hop)
    return eigenvalues, eigenvectors


def qaoa_state(params, costs, mixer):
    eigenvalues, eigenvectors = mixer
    m = costs.ndim
    p = len(params) // 2
    state = np.full(costs.shape, 1.0 / np.sqrt(costs.size), dtype=np.complex128)
    for layer in range(p):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        state = state * np.exp(-1j * gamma * costs)
        unitary = (eigenvectors * np.exp(-1j * beta * eigenvalues)) @ eigenvectors.T
        for axis in range(m):
            state = np.moveaxis(np.tensordot(unitary, state, axes=([1], [axis])), 0, axis)
    return state


def choose_patches(graph, labels, size, count, rng):
    n = graph.shape[0]
    degree_labels = []
    for cell in range(n):
        neighbours = graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]]
        degree_labels.append(len(set(labels[neighbours])) > 1 or np.any(labels[neighbours] != labels[cell]))
    boundary = np.flatnonzero(degree_labels)
    pool = boundary if len(boundary) >= count else np.arange(n)
    patches, tries = [], 0
    while len(patches) < count and tries < 50 * count:
        tries += 1
        start = int(rng.choice(pool))
        patch, frontier = [start], [start]
        while frontier and len(patch) < size:
            cell = frontier.pop(0)
            neighbours = list(graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]])
            rng.shuffle(neighbours)
            for b in neighbours:
                if b not in patch and len(patch) < size:
                    patch.append(int(b))
                    frontier.append(int(b))
        if len(patch) == size:
            patches.append(patch)
    return patches
