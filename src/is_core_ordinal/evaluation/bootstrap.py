"""Percentile intervals from paper-level paired resampling."""

import numpy as np


def interval(truth, predicted, *, samples=5000, seed=0):
    """Compute quadratic kappa from moments in bounded batches."""
    rng = np.random.default_rng(seed)
    estimates = []
    if samples < 1:
        raise ValueError("Specify a positive bootstrap sample count")
    batch = max(1, min(256, 500000 // len(truth)))
    for start in range(0, samples, batch):
        indices = rng.integers(0, len(truth), size=(min(batch, samples - start), len(truth)))
        y, p = truth[indices], predicted[indices]
        chance = y.var(1) + p.var(1) + (y.mean(1) - p.mean(1)) ** 2
        defined = chance > 0
        errors = np.mean((y - p) ** 2, axis=1)
        estimates.extend(1 - errors[defined] / chance[defined])
    if not estimates:
        return None
    return np.quantile(estimates, [0.025, 0.975]).tolist()
