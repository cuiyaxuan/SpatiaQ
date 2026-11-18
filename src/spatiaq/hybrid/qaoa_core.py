"""Ordinal QUBO and small-block, statevector-simulated QAOA."""

import numpy as np


def knn_graph(coords, k):
    from scipy.sparse import csr_matrix
    from sklearn.neighbors import NearestNeighbors

    n = len(coords)
    k = min(int(k), n - 1)
    if k < 1:
        return csr_matrix((n, n))
    index = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(
        coords, return_distance=False
    )[:, 1:]
    rows = np.repeat(np.arange(n), k)
    graph = csr_matrix((np.ones(len(rows)), (rows, index.ravel())), shape=(n, n))
    graph = ((graph + graph.T) > 0).astype(np.float64)
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph.tocsr()


def ordinal_penalty(classes, order, w2):
    rank = {str(label): i for i, label in enumerate(order)}
    values = np.array([rank.get(str(x), np.nan) for x in classes])
    difference = np.abs(values[:, None] - values[None, :])
    weights = np.where(difference == 0, 0.0, np.where(difference == 1, 1.0, float(w2)))
    weights[np.isnan(difference)] = float(w2)
    np.fill_diagonal(weights, 0.0)
    return weights


def energy(unary, graph, weights, lam, labels):
    onehot = np.eye(unary.shape[1])[labels]
    field = graph @ onehot
    pair = 0.5 * np.sum(field * weights[labels])
    return float(unary[np.arange(len(labels)), labels].sum() + lam * pair)


def anneal(unary, graph, weights, lam, seed=0, sweeps=40):
    rng = np.random.default_rng(seed)
    n, n_classes = unary.shape
    eye = np.eye(n_classes)
    labels = unary.argmin(1)
    field = np.asarray(graph @ eye[labels])
    temperatures = list(
        2.0 * (0.02 / 2.0) ** (np.arange(sweeps) / max(1, sweeps - 1))
    ) + [0.0] * 10
    graph_csc = graph.tocsc()
    for temperature in temperatures:
        changes = 0
        for block in np.array_split(rng.permutation(n), 16):
            local = unary[block] + lam * field[block] @ weights
            if temperature:
                logits = -(local - local.min(1, keepdims=True)) / temperature
                probability = np.exp(logits)
                probability /= probability.sum(1, keepdims=True)
                new = (probability.cumsum(1) > rng.random((len(block), 1))).argmax(1)
            else:
                new = local.argmin(1)
            moved = new != labels[block]
            if moved.any():
                cells = block[moved]
                delta = eye[new[moved]] - eye[labels[cells]]
                field += np.asarray(graph_csc[:, cells] @ delta)
                labels[cells] = new[moved]
                changes += int(moved.sum())
        if temperature == 0 and changes == 0:
            break
    return labels


def path_mixer(classes, order):
    rank = {str(label): i for i, label in enumerate(order)}
    ranks = np.array([rank.get(str(x), 1e9) for x in classes])
    sequence = np.argsort(ranks, kind="mergesort")
    hop = np.zeros((len(classes), len(classes)))
    for a, b in zip(sequence[:-1], sequence[1:]):
        hop[a, b] = hop[b, a] = 1.0
    return np.linalg.eigh(hop)


def patch_costs(cells, unary, graph, weights, lam, context):
    m, n_classes = len(cells), unary.shape[1]
    inside = {cell: i for i, cell in enumerate(cells)}
    costs = np.zeros((n_classes,) * m)
    for i, cell in enumerate(cells):
        local = unary[cell].copy()
        for neighbour in graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]]:
            if neighbour not in inside:
                local += lam * weights[:, context[neighbour]]
        shape = [1] * m
        shape[i] = n_classes
        costs += local.reshape(shape)
    for i, cell in enumerate(cells):
        for neighbour in graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]]:
            j = inside.get(neighbour)
            if j is None or j <= i:
                continue
            shape = [1] * m
            shape[i] = shape[j] = n_classes
            costs += lam * weights.reshape(shape)
    return costs


def normalise(costs):
    low = float(costs.min())
    span = max(float(costs.max() - low), 1e-9)
    return (costs - low) / span


def qaoa_state(params, normalised_costs, mixer):
    eigenvalues, eigenvectors = mixer
    state = np.full(
        normalised_costs.shape, 1.0 / np.sqrt(normalised_costs.size), dtype=np.complex128
    )
    for layer in range(len(params) // 2):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        state *= np.exp(-1j * gamma * normalised_costs)
        unitary = (eigenvectors * np.exp(-1j * beta * eigenvalues)) @ eigenvectors.T
        for axis in range(normalised_costs.ndim):
            state = np.moveaxis(
                np.tensordot(unitary, state, axes=([1], [axis])), 0, axis
            )
    return state


def normalise_batch(costs):
    batch = np.stack(costs).astype(np.float64)
    axes = tuple(range(1, batch.ndim))
    low = batch.min(axis=axes, keepdims=True)
    span = np.maximum(batch.max(axis=axes, keepdims=True) - low, 1e-9)
    result = (batch - low) / span
    return result, np.isclose(result, 0.0, atol=1e-9)


def batch_probabilities(params, costs, mixer):
    eigenvalues, eigenvectors = mixer
    state = np.full(
        costs.shape, 1.0 / np.sqrt(np.prod(costs.shape[1:])), dtype=np.complex128
    )
    for layer in range(len(params) // 2):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        state *= np.exp(-1j * gamma * costs)
        unitary = (eigenvectors * np.exp(-1j * beta * eigenvalues)) @ eigenvectors.T
        for axis in range(1, costs.ndim):
            state = np.moveaxis(
                np.tensordot(unitary, state, axes=([1], [axis])), 0, axis
            )
    return np.abs(state) ** 2


def train_angles(train_costs, validation_costs, mixer, depth, shots, rng, restarts=8):
    from scipy.optimize import minimize

    train, optimum = normalise_batch(train_costs)
    if validation_costs:
        validation, validation_optimum = normalise_batch(validation_costs)
    else:
        validation, validation_optimum = train, optimum

    def measures(params, costs, ground):
        probability = batch_probabilities(params, costs, mixer)
        axes = tuple(range(1, costs.ndim))
        expected = np.sum(probability * costs, axis=axes)
        p_opt = np.clip(np.sum(probability * ground, axis=axes), 0, 1)
        return expected, 1.0 - (1.0 - p_opt) ** shots

    def energy_objective(params):
        return float(measures(params, train, optimum)[0].mean())

    def hit_objective(params):
        return float(-measures(params, train, optimum)[1].mean())

    previous = []
    for p in range(1, depth + 1):
        starts = []
        for old in previous:
            starts.extend([np.r_[old, old[-2:]], np.r_[old, 0.5 * old[-2:]]])
        while len(starts) < restarts:
            starts.append(np.array([
                value for _ in range(p)
                for value in (rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi / 2, np.pi / 2))
            ]))
        constraints = [
            {"type": "ineq", "fun": lambda x, i=i: np.pi / 2 - abs(x[i])}
            for i in range(1, 2 * p, 2)
        ]
        fitted = [
            minimize(
                energy_objective, start, method="COBYLA", constraints=constraints,
                options={"maxiter": 400, "rhobeg": 0.4},
            ).x
            for start in starts
        ]
        fitted.sort(key=energy_objective)
        previous = fitted[:3]
    candidates = previous + [
        minimize(
            hit_objective, value, method="COBYLA",
            constraints=[
                {"type": "ineq", "fun": lambda x, i=i: np.pi / 2 - abs(x[i])}
                for i in range(1, len(value), 2)
            ],
            options={"maxiter": 400, "rhobeg": 0.4},
        ).x
        for value in previous
    ]
    scored = []
    for value in candidates:
        energy_value, hit = measures(value, validation, validation_optimum)
        scored.append((float(hit.mean()), -float(energy_value.mean()), value))
    best = max(scored, key=lambda x: (x[0], x[1]))[2]
    _, tr_hit = measures(best, train, optimum)
    va_energy, va_hit = measures(best, validation, validation_optimum)
    return best, {
        "angles": [float(x) for x in best], "depth": depth,
        "n_train_blocks": len(train), "n_validation_blocks": len(validation),
        "train_hit": float(tr_hit.mean()), "validation_hit": float(va_hit.mean()),
        "validation_energy": float(va_energy.mean()),
    }


def choose_patches(graph, labels, size, count, rng):
    boundary = []
    for cell in range(graph.shape[0]):
        neighbours = graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]]
        if len(neighbours) and np.any(labels[neighbours] != labels[cell]):
            boundary.append(cell)
    pool = np.asarray(boundary if len(boundary) >= count else np.arange(graph.shape[0]))
    patches, tries = [], 0
    while len(patches) < count and tries < 50 * count:
        tries += 1
        start = int(rng.choice(pool))
        patch, frontier = [start], [start]
        while frontier and len(patch) < size:
            cell = frontier.pop(0)
            neighbours = list(graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]])
            rng.shuffle(neighbours)
            for neighbour in neighbours:
                if neighbour not in patch and len(patch) < size:
                    patch.append(int(neighbour))
                    frontier.append(int(neighbour))
        if len(patch) == size:
            patches.append(patch)
    return patches


def partition(graph, block_size, rng):
    free = np.ones(graph.shape[0], dtype=bool)
    blocks = []
    for start in rng.permutation(graph.shape[0]):
        if not free[start]:
            continue
        block, frontier = [int(start)], [int(start)]
        free[start] = False
        while frontier and len(block) < block_size:
            cell = frontier.pop(0)
            neighbours = graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]]
            for neighbour in rng.permutation(neighbours):
                if free[neighbour] and len(block) < block_size:
                    free[neighbour] = False
                    block.append(int(neighbour))
                    frontier.append(int(neighbour))
        blocks.append(block)
    return blocks


def qaoa_descent(start, blocks, unary, graph, weights, lam, angles, mixer, shots, sweeps, rng):
    labels = start.copy()
    hits = solved = 0
    by_size = {}
    for _ in range(sweeps):
        changed = 0
        for block_index in rng.permutation(len(blocks)):
            cells = blocks[block_index]
            costs = patch_costs(cells, unary, graph, weights, lam, labels)
            current = costs[tuple(labels[cells])]
            probability = np.abs(qaoa_state(angles[len(cells)], normalise(costs), mixer)) ** 2
            probability = probability.reshape(-1)
            probability /= probability.sum()
            samples = rng.choice(len(probability), shots, p=probability)
            flat = costs.reshape(-1)
            best = int(samples[np.argmin(flat[samples])])
            choice = np.unravel_index(best, costs.shape)
            hit = int(np.isclose(flat[best], flat.min()))
            hits += hit
            solved += 1
            count = by_size.setdefault(len(cells), [0, 0])
            count[0] += hit
            count[1] += 1
            if costs[choice] < current - 1e-12:
                labels[cells] = np.asarray(choice)
                changed += 1
        if not changed:
            break
    return labels, hits / max(1, solved), {k: h / n for k, (h, n) in by_size.items()}
