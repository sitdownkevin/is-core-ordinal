"""Pilot estimation and the fixed recommendation for human review."""

import numpy as np

from . import kernel_ridge as kernel
from . import theory_application, theory_extension
from .ordinal import boundaries

PILOT = {"te": theory_extension.PILOT, "ta": theory_application.PILOT}
IMPORTANCE = {"te": 1.0, "ta": 0.5}
PENALTY = 5.0


def fit(data, counts, labels):
    names = [name for name in data if any(name in weights for weights in PILOT.values())]
    state = kernel.fit_state(data, counts, names)
    blocks = kernel.blocks(state, data, counts)
    grams, spread = kernel.gram_matrices(blocks)
    for dim, weights in PILOT.items():
        y = labels[dim]
        if y.var() == 0:
            raise ValueError(f"Pilot labels for {dim} must vary")
        matrix = sum(w * grams[k] for k, w in weights.items())
        target = boundaries(y)
        alpha = 1.0 if dim == "te" else 10.0
        dual, _, _ = kernel.solve_ridge(matrix, target, alpha)
        params = kernel.coefficients(blocks, dual, target.mean(0), weights, spread)
        state[dim] = dict(**params, mean=y.mean(), variance=y.var())
    return state


def priority(screen, data, counts):
    features = kernel.blocks(screen, data, counts)
    values = np.zeros(counts.shape[0])
    for dim, weight in IMPORTANCE.items():
        head = screen[dim]
        bounded = np.clip(kernel.apply(head, features), 0.0, 1.0)
        shift = (bounded.sum(1) - head["mean"]) ** 2 / head["variance"]
        uncertainty = (bounded * (1.0 - bounded)).mean(1)
        values += weight * (shift - PENALTY * uncertainty)
    return values
