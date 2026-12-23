"""Exact Sobol indices for a full grid of discrete choices (functional ANOVA)."""
from itertools import combinations

import numpy as np


def sobol_full_grid(y, names, probs=None):
    """Decompose the variance of y, an array with one axis per factor.

    probs holds level probabilities per axis (equal by default). Inputs are independent by construction.
    """
    y = np.asarray(y, float)
    if y.ndim != len(names):
        raise ValueError("Need one name per axis.")
    p = [np.full(n, 1 / n) for n in y.shape] if probs is None else [np.asarray(q, float) / np.sum(q) for q in probs]

    def mean_over(a, axes):
        for ax in axes:
            shape = [1] * y.ndim
            shape[ax] = -1
            a = (a * p[ax].reshape(shape)).sum(ax, keepdims=True)
        return a

    everything = range(y.ndim)
    effect, share = {}, {}
    for size in range(y.ndim + 1):
        for u in combinations(everything, size):
            e = mean_over(y, [a for a in everything if a not in u])
            for v in effect:
                if set(v) < set(u):
                    e = e - effect[v]
            effect[u] = e
            if u:
                share[u] = float(mean_over(e**2, u).squeeze())
    total = sum(share.values())
    label = {u: ":".join(names[a] for a in u) for u in share}
    if total <= 1e-24:
        return {"variance": 0.0, "terms": {label[u]: 0.0 for u in share}, "first": dict.fromkeys(names, 0.0),
                "total": dict.fromkeys(names, 0.0)}
    return {"variance": total, "terms": {label[u]: v / total for u, v in share.items()},
            "first": {names[a]: share[(a,)] / total for a in everything},
            "total": {names[a]: sum(v for u, v in share.items() if a in u) / total for a in everything}}
