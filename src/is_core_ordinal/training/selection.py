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


def select(initial, initial_data, rows, data, *, min_df, reserve_fraction):
    """Use pilot predictions only to determine membership of the training sample."""
    if any({"te", "ta", "inner"} & row.keys() for row in rows):
        raise ValueError("Selection expects unlabeled candidates")
    size = int(np.ceil(len(rows) * reserve_fraction))
    if not 0 < size < len(rows):
        raise ValueError("Reserve at least one paper and retain at least one candidate")

    counter, counts = kernel.word_counts(initial, min_df=min_df)
    names = [k for k in initial_data if any(k in weights for weights, _, _ in PILOT.values())]
    state = kernel.fit_state(initial_data, counts, names)
    blocks = kernel.blocks(state, initial_data, counts)
    grams, spread = kernel.gram_matrices(blocks)
    candidates = kernel.blocks(state, data, counter.transform(clean(r["text"]) for r in rows))

    values = np.zeros(len(rows))
    for dim, (weights, alpha, importance) in PILOT.items():
        y = np.asarray([r[dim] for r in initial])
        if y.var() == 0:
            raise ValueError(f"Pilot labels for {dim} must vary")
        matrix = sum(w * grams[k] for k, w in weights.items())
        target = boundaries(y)
        dual, _, _ = kernel.solve_ridge(matrix, target, alpha)
        head = kernel.coefficients(blocks, dual, target.mean(0), weights, spread)
        bounded = np.clip(kernel.apply(head, candidates), 0.0, 1.0)
        shift = (bounded.sum(1) - y.mean()) ** 2 / y.var()
        uncertainty = (bounded * (1.0 - bounded)).mean(1)
        values += importance * (shift - 5.0 * uncertainty)

    rank = np.lexsort(([r["key"] for r in rows], -values))
    if values[rank[size - 1]] == values[rank[size]]:
        raise ValueError("The cutoff is tied. Choose a fraction with a distinct boundary.")
    # Preserve corpus order within the acquired subset.
    return np.sort(rank[size:])
