"""Whole-Section QUBO smoothing solved by QAOA (exact simulation of the QAOA circuit).

Every Section is partitioned into connected blocks of <= m cells (m = 3: at most 3 x 7 = 21
qubits).  Each sweep visits the blocks in random order; a block's sub-problem (its cells, with
the neighbours outside the block fixed to their current labels) is solved by constraint-preserving
QAOA (ordinal XY path mixer, depth p, fixed transferred angles): `shots` samples are drawn from the
QAOA output distribution and the lowest-energy sample is accepted only if it lowers the energy.
"""

import numpy as np

from .qaoa_angles import ANGLE_SETTINGS, block_metrics, normalise_batch, train_robust_angles
from .qubo import anneal, choose_patches, knn_graph, ordinal_penalty, patch_costs, path_mixer, qaoa_state
from .qubo import section_coordinates


def normalised(costs):
    low = costs.min()
    span = max(float(costs.max() - low), 1e-9)
    return (costs - low) / span


class SectionData:
    """Graph, unary costs, mixer and the two angle-training contexts of one Section."""

    def __init__(self, item, adata, cfg, order, k, lam, w2, context_sweeps=6, seed=0):
        self.item = item
        self.classes = item["classes"]
        self.key = tuple(self.classes)
        self.lam, self.w2 = float(lam), float(w2)
        self.coords, self.donor = section_coordinates(adata, cfg, item["section"], item["cells"])
        self.graph = knn_graph(self.coords, k)
        self.unary = -np.log(np.clip(item["probabilities"], 1e-9, 1.0))
        self.weights = ordinal_penalty(self.classes, order, 1.0, self.w2)
        self.mixer = path_mixer(self.classes, order)
        self.start = self.unary.argmin(axis=1)
        self._late = None
        self._context_sweeps, self._seed = context_sweeps, seed

    @property
    def late(self):
        if self._late is None:
            self._late = anneal(self.unary, self.graph, self.weights, self.lam,
                                sweeps=self._context_sweeps, seed=self._seed)
        return self._late

    def blocks(self, size, count, rng):
        out = []
        for context in (self.start, self.late):
            for cells in choose_patches(self.graph, context, size, count, rng):
                out.append(patch_costs(cells, self.unary, self.graph, self.weights, self.lam, context))
        return out


def train_angles(items, prepare, block_size, depth, shots, rng, angle_sections=8, val_sections=2,
                 blocks_per_section=16):
    """One angle set per block size 1..block_size for the Sections in `items` (same class set)."""
    chosen = [items[i] for i in rng.permutation(len(items))[:angle_sections]]
    n_val = min(val_sections, max(0, len(chosen) - 1))
    val_items, train_items = chosen[:n_val], chosen[n_val:]
    train_data = [prepare(it) for it in train_items]
    val_data = [prepare(it) for it in val_items]
    mixer = train_data[0].mixer
    angles, log = {}, {"trained_on": [it["section"] for it in train_items],
                       "validated_on": [it["section"] for it in val_items], "sizes": {}}
    for size in range(1, block_size + 1):
        train = normalise_batch([c for d in train_data for c in d.blocks(size, blocks_per_section, rng)])
        val_costs = [c for d in val_data for c in d.blocks(size, blocks_per_section, rng)]
        val = normalise_batch(val_costs) if val_costs else None
        params, info = train_robust_angles(train, val, mixer, depth, rng, shots=shots, **ANGLE_SETTINGS)
        angles[size] = params
        log["sizes"][str(size)] = info
        print(f"  angles: classes={len(mixer[0])} block size={size}: train_hit={info['train_hit']:.3f} "
              f"val_hit={info['val_hit']:.3f} |beta|max={info['max_abs_beta']:.2f}", flush=True)
    return angles, log


def partition(graph, block_size, rng):
    """Cover all cells with connected blocks of <= block_size cells (randomised BFS growth)."""
    n = graph.shape[0]
    free = np.ones(n, dtype=bool)
    blocks = []
    for start in rng.permutation(n):
        if not free[start]:
            continue
        block, frontier = [int(start)], [int(start)]
        free[start] = False
        while frontier and len(block) < block_size:
            cell = frontier.pop(0)
            neighbours = graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]]
            for b in rng.permutation(neighbours):
                if free[b] and len(block) < block_size:
                    free[b] = False
                    block.append(int(b))
                    frontier.append(int(b))
        blocks.append(block)
    return blocks


def qaoa_descent(labels, blocks, data, angles, sweeps, shots, rng):
    """Block-coordinate descent with QAOA samples; returns labels, overall and per-size optimum hit rates."""
    labels = labels.copy()
    hits = solves = 0
    by_size = {}
    for _ in range(sweeps):
        changed = 0
        for index in rng.permutation(len(blocks)):
            cells = blocks[index]
            costs = patch_costs(cells, data.unary, data.graph, data.weights, data.lam, labels)
            current = costs[tuple(labels[cells])]
            probabilities = np.abs(qaoa_state(angles[len(cells)], normalised(costs), data.mixer)) ** 2
            probabilities = probabilities.reshape(-1) / probabilities.sum()
            samples = rng.choice(probabilities.size, size=shots, p=probabilities)
            flat = costs.reshape(-1)
            best = samples[np.argmin(flat[samples])]
            hit = int(np.isclose(flat[best], costs.min()))
            hits += hit
            solves += 1
            count = by_size.setdefault(len(cells), [0, 0])
            count[0] += hit
            count[1] += 1
            choice = np.unravel_index(int(best), costs.shape)
            if costs[choice] < current - 1e-12:
                labels[cells] = np.array(choice)
                changed += 1
        if changed == 0:
            break
    return labels, (hits / solves if solves else np.nan), {s: h / n for s, (h, n) in by_size.items()}


def smoothed_log_probabilities(data, labels):
    """Log of the per-cell layer probabilities of the smoothed result (conditional Gibbs posterior, T = 1).

    With every other cell fixed to its final layer, cell i gets
        p_i(c)  proportional to  exp(-[U_i(c) + lam * sum_j W(c, y_j)])  =  p_classifier_i(c) * exp(-lam * sum_j W(c, y_j)),
    i.e. the classifier probability re-weighted by the ordinal penalty to its k = 50 neighbours.
    lam = 0 gives back the classifier probabilities exactly.  Kept in log space (no underflow) so that a
    calibration temperature can be applied later:  p_T  proportional to  p_1 ** (1 / T)  (argmax unchanged).
    """
    field = np.asarray(data.graph @ np.eye(data.unary.shape[1])[labels])
    local = data.unary + data.lam * field @ data.weights
    return log_softmax(-local).astype(np.float32)


def log_softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def tempered_probabilities(log_prob, temperature):
    """Calibrated probabilities p_T proportional to exp(log p_1 / T)."""
    return np.exp(log_softmax(np.asarray(log_prob, dtype=np.float64) / float(temperature))).astype(np.float32)


def smoothed_probabilities(data, labels, temperature=1.0):
    return tempered_probabilities(smoothed_log_probabilities(data, labels), temperature)


def qaoa_marginals(data, labels, blocks, angles):
    """Per-cell layer probabilities measured from the QAOA circuit.

    Each block (its neighbours fixed to the final labels) is prepared with the transferred QAOA angles;
    the probability that a measurement gives layer c for cell i is the marginal of |psi|^2.
    """
    out = np.zeros(data.unary.shape, dtype=np.float32)
    for cells in blocks:
        costs = patch_costs(cells, data.unary, data.graph, data.weights, data.lam, labels)
        prob = np.abs(qaoa_state(angles[len(cells)], normalised(costs), data.mixer)) ** 2
        prob = prob / prob.sum()
        for axis, cell in enumerate(cells):
            out[cell] = prob.sum(axis=tuple(a for a in range(prob.ndim) if a != axis))
    return out


def probability_scores(truth, classes, prob):
    """Log-loss and multi-class Brier score of test cells whose true layer is one of `classes`."""
    index = {c: i for i, c in enumerate(classes)}
    keep = np.array([str(t) in index for t in truth], dtype=bool)
    if not keep.any():
        return {"log_loss": np.nan, "brier": np.nan}
    target = np.array([index[str(t)] for t in truth[keep]])
    p = np.clip(prob[keep].astype(np.float64), 1e-9, 1.0)
    onehot = np.eye(len(classes))[target]
    return {"log_loss": float(-np.mean(np.log(p[np.arange(len(target)), target]))),
            "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1)))}


def angles_to_json(angles, log):
    return {"angles": {str(s): [float(a) for a in v] for s, v in angles.items()}, **log}


def check_hit(angles, data, size, rng, count=16, shots=16):
    """Held-out diagnostic: hit probability of the transferred angles on fresh blocks of this Section."""
    costs = data.blocks(size, count, rng)
    if not costs:
        return np.nan
    norm, opt = normalise_batch(costs)
    return float(block_metrics(angles[size], norm, opt, data.mixer, shots)[1].mean())
