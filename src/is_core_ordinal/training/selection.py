"""Select additional training articles from an unlabeled development pool."""

import numpy as np

from ..features.linguistic import clean
from ..models import kernel_ridge as kernel
from ..models import theory_application, theory_extension
from ..models.ordinal import boundaries

# Each dimension specifies its pilot feature weights, ridge penalty and contribution to ranking.
PILOT = {
    "te": (theory_extension.PILOT, 1.0, 1.0),
    "ta": (theory_application.PILOT, 10.0, 0.5),
}


def pilot_estimates(initial, initial_data, rows, data, *, min_df):
    """Fit the pilot and retain its boundary estimates for unlabeled candidates."""
    if any({"te", "ta", "inner"} & row.keys() for row in rows):
        raise ValueError("Selection expects unlabeled candidates")

    counter, counts = kernel.word_counts(initial, min_df=min_df)
    names = [k for k in initial_data if any(k in weights for weights, _, _ in PILOT.values())]
    state = kernel.fit_state(initial_data, counts, names)
    blocks = kernel.blocks(state, initial_data, counts)
    grams, spread = kernel.gram_matrices(blocks)
    candidates = kernel.blocks(state, data, counter.transform(clean(r["text"]) for r in rows))

    estimates = {}
    for dim, (weights, alpha, _) in PILOT.items():
        y = np.asarray([r[dim] for r in initial])
        if y.var() == 0:
            raise ValueError(f"Pilot labels for {dim} must vary")
        matrix = sum(w * grams[k] for k, w in weights.items())
        target = boundaries(y)
        dual, _, _ = kernel.solve_ridge(matrix, target, alpha)
        head = kernel.coefficients(blocks, dual, target.mean(0), weights, spread)
        estimates[dim] = np.clip(kernel.apply(head, candidates), 0.0, 1.0)
        estimates[dim + "_moments"] = np.array([y.mean(), y.var()])
    return estimates


def reserve(estimates, fraction):
    """Return the reserved positions in candidate order."""
    n = len(estimates["ta"])
    size = int(np.ceil(n * fraction))
    if not 0 < size < n:
        raise ValueError("Reserve at least one paper and retain at least one candidate")

    values = np.zeros(n)
    for dim, (_, _, importance) in PILOT.items():
        bounded = estimates[dim]
        mean, variance = estimates[dim + "_moments"]
        shift = (bounded.sum(1) - mean) ** 2 / variance
        uncertainty = (bounded * (1.0 - bounded)).mean(1)
        values += importance * (shift - 5.0 * uncertainty)

    rank = np.argsort(-values)
    if values[rank[size - 1]] == values[rank[size]]:
        raise ValueError("The cutoff is tied. Choose a fraction with a distinct boundary.")
    return np.sort(rank[:size])


def select(initial, initial_data, rows, data, *, min_df, reserve_fraction):
    """Use pilot predictions only to determine membership of the training sample."""
    estimates = pilot_estimates(initial, initial_data, rows, data, min_df=min_df)
    return np.setdiff1d(np.arange(len(rows)), reserve(estimates, reserve_fraction))
