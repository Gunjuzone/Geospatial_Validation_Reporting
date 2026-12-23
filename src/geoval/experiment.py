"""Part A: run every combination of choices on repeated block draws and decompose the variance."""
from itertools import product

import numpy as np

from .metrics import evaluate
from .sobol import sobol_full_grid


def draw_blocks(group, n_per_region, rng):
    """Random blocks without replacement, the same number in each region."""
    return np.concatenate([rng.choice(np.flatnonzero(group == g), n_per_region, replace=False)
                           for g in np.unique(group)])


def run_grid(caches, factors, n_draw, n_per_region, seed, metric="rmse", **limits):
    """Metric for every product and combination. Shape: (product, draw, *levels).

    All products and combinations share the same block draws, so differences are paired.
    """
    group = next(iter(caches.values())).group
    if any(not np.array_equal(c.group, group) for c in caches.values()):
        raise ValueError("Products must share the same blocks.")
    rng = np.random.default_rng(seed)
    names, levels = list(factors), [list(v) for v in factors.values()]
    y = np.empty([len(caches), n_draw] + [len(v) for v in levels])
    for d in range(n_draw):
        idx = draw_blocks(group, n_per_region, rng)
        for i, cache in enumerate(caches.values()):
            sample = cache.take(idx)
            for pos in product(*(range(len(v)) for v in levels)):
                choice = {n: v[q] for n, v, q in zip(names, levels, pos)}
                y[(i, d) + pos] = evaluate(sample, **choice, **limits)[metric]
    return y


def decompose(y, names, probs=None):
    """Sobol shares with the block draw as an extra factor. Its total share is the sampling noise."""
    p = None if probs is None else [np.full(y.shape[0], 1.0)] + list(probs)
    return sobol_full_grid(y, ["draw"] + list(names), p)


def sign_change(diff, baseline):
    """Share of runs whose product difference has the opposite sign to the baseline choice in the same draw."""
    base = diff[(slice(None),) + tuple(baseline)]
    return float((np.sign(diff) != np.sign(base.reshape((-1,) + (1,) * (diff.ndim - 1)))).mean())
