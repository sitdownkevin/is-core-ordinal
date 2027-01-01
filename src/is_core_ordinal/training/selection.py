"""Choose papers for additional annotation from a label-free candidate pool."""

import numpy as np

from ..features.linguistic import clean
from ..models import review


def select(screen, rows, data, reserve_fraction):
    if any({"te", "ta", "inner"} & row.keys() for row in rows):
        raise ValueError("Selection expects unlabeled candidates")
    counts = screen["counter"].transform(clean(row["text"]) for row in rows)
    priority = review.priority(screen, data, counts)
    size = int(np.ceil(len(rows) * reserve_fraction))
    if not 0 < size < len(rows):
        raise ValueError("Reserve at least one paper and retain at least one candidate")
    rank = np.lexsort(([r["key"] for r in rows], -priority))
    high, low = priority[rank[size - 1]], priority[rank[size]]
    if high == low:
        raise ValueError("The cutoff is tied. Choose a fraction with a distinct boundary.")
    cutoff = (high + low) / 2
    return np.flatnonzero(priority < cutoff), float(cutoff)
