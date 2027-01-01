"""Paper-level separation of the pilot and the unlabeled candidate pool."""

import numpy as np


def partition(rows, fold):
    if any("inner" not in row for row in rows):
        raise ValueError("Supply an inner fold for every development paper")
    pilot = np.array([row["inner"] == fold for row in rows])
    if pilot.sum() < 2 or (~pilot).sum() < 2:
        raise ValueError("The pilot and candidate pool must each contain at least two papers")
    return np.flatnonzero(pilot), np.flatnonzero(~pilot)


def subset(data, indices):
    return {key: array[indices] for key, array in data.items()}
