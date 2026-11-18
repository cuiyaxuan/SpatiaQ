"""Robust, transferable QAOA angles for the block-wise QUBO smoothing.

The angles are trained once per (run, train fraction) and then reused for every block of every
Section, the way a QPU would be used (no per-block optimisation):

  * blocks pooled from several Sections and from two contexts (classifier argmax and a short
    annealing run, i.e. early and late in the descent);
  * one angle set per block size (1..m);
  * layer-wise growth p = 1..depth with warm starts plus random restarts;
  * |beta| <= pi/2 (shorter mixer, fewer gates on hardware);
  * candidates fine-tuned on the probability that `shots` samples contain the block optimum,
    and the final angles selected on blocks of held-out Sections.

Only the energies of the QUBO are used - no labels.  Exact statevector simulation, batched over blocks.
"""

import numpy as np

ANGLE_SETTINGS = dict(restarts=8, beta_bound=np.pi / 2, select_by="hit", finetune_hit=True, keep=3)


def normalise_batch(costs_list):
    """Stack equal-shape blocks; each block's energies scaled to [0, 1]."""
    batch = np.stack([np.asarray(c, dtype=np.float64) for c in costs_list])
    axes = tuple(range(1, batch.ndim))
    low = batch.min(axis=axes, keepdims=True)
    span = np.maximum(batch.max(axis=axes, keepdims=True) - low, 1e-9)
    norm = (batch - low) / span
    optimum = np.isclose(norm, 0.0, atol=1e-9)
    return norm, optimum


def batched_probabilities(params, norm, mixer):
    """|QAOA state|^2 for a batch of blocks, shape (B,) + (C,)*m."""
    eigenvalues, eigenvectors = mixer
    m = norm.ndim - 1
    size = int(np.prod(norm.shape[1:]))
    state = np.full(norm.shape, 1.0 / np.sqrt(size), dtype=np.complex128)
    for layer in range(len(params) // 2):
        gamma, beta = params[2 * layer], params[2 * layer + 1]
        state = state * np.exp(-1j * gamma * norm)
        unitary = (eigenvectors * np.exp(-1j * beta * eigenvalues)) @ eigenvectors.T
        for axis in range(1, m + 1):
            state = np.moveaxis(np.tensordot(unitary, state, axes=([1], [axis])), 0, axis)
    return np.abs(state) ** 2


def block_metrics(params, norm, optimum, mixer, shots):
    """Per-block expected normalised energy and hit probability 1 - (1 - P(opt))^shots."""
    prob = batched_probabilities(params, norm, mixer)
    axes = tuple(range(1, norm.ndim))
    energy = np.sum(prob * norm, axis=axes)
    p_opt = np.clip(np.sum(prob * optimum, axis=axes), 0.0, 1.0)
    return energy, 1.0 - (1.0 - p_opt) ** shots


def _minimise(objective, start, beta_bound, maxiter):
    from scipy.optimize import minimize

    constraints = ()
    if beta_bound and beta_bound > 0:
        constraints = [{"type": "ineq", "fun": (lambda x, i=i: beta_bound - abs(x[i]))}
                       for i in range(1, len(start), 2)]
    fit = minimize(objective, np.asarray(start, dtype=float), method="COBYLA", constraints=constraints,
                   options={"maxiter": maxiter, "rhobeg": 0.4})
    x = fit.x.copy()
    if beta_bound and beta_bound > 0:
        x[1::2] = np.clip(x[1::2], -beta_bound, beta_bound)
    return x


def train_robust_angles(train, val, mixer, depth, rng, restarts=8, beta_bound=np.pi / 2, shots=16,
                        select_by="hit", finetune_hit=True, keep=3, maxiter=400):
    """train / val: (norm, optimum) tuples from normalise_batch.  Returns (angles, info)."""
    norm, optimum = train

    def energy_objective(x):
        return float(block_metrics(x, norm, optimum, mixer, shots)[0].mean())

    def hit_objective(x):
        return float(-block_metrics(x, norm, optimum, mixer, shots)[1].mean())

    beta_high = beta_bound if beta_bound and beta_bound > 0 else np.pi
    previous = []
    for p in range(1, depth + 1):
        starts = []
        for prev in previous:  # warm starts: repeat the last layer / add a small new layer
            starts.append(np.concatenate([prev, prev[-2:]]))
            starts.append(np.concatenate([prev, [0.5 * prev[-2], 0.5 * prev[-1]]]))
        for _ in range(restarts):
            starts.append(np.concatenate([[rng.uniform(-np.pi, np.pi), rng.uniform(-beta_high, beta_high)]
                                          for _ in range(p)]))
        fits = [_minimise(energy_objective, s, beta_bound, maxiter) for s in starts]
        fits.sort(key=energy_objective)
        previous = fits[:keep]
    candidates = list(previous)
    if finetune_hit:
        candidates += [_minimise(hit_objective, c, beta_bound, maxiter) for c in previous]

    val_norm, val_opt = val if val is not None else train

    def score(x):
        energy, hit = block_metrics(x, val_norm, val_opt, mixer, shots)
        return energy.mean(), hit.mean()

    scored = [(c,) + score(c) for c in candidates]
    if select_by == "hit":
        best = max(scored, key=lambda t: t[2])
    else:
        best = min(scored, key=lambda t: t[1])
    angles = best[0]
    tr_energy, tr_hit = block_metrics(angles, norm, optimum, mixer, shots)
    va_energy, va_hit = block_metrics(angles, val_norm, val_opt, mixer, shots)
    info = {"angles": [float(a) for a in angles], "depth": depth, "n_train_blocks": int(len(norm)),
            "n_val_blocks": int(len(val_norm)), "train_energy": float(tr_energy.mean()),
            "train_hit": float(tr_hit.mean()), "val_energy": float(va_energy.mean()),
            "val_hit": float(va_hit.mean()), "val_hit_p10": float(np.quantile(va_hit, 0.1)),
            "val_share_hit_ge_0.9": float(np.mean(va_hit >= 0.9)),
            "max_abs_beta": float(np.max(np.abs(angles[1::2]))), "n_candidates": len(candidates)}
    return angles, info
