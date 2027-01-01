"""Cumulative regression at the eight adjacent rating boundaries."""

import numpy as np


def boundaries(y):
    return (y[:, None] > np.arange(8)).astype(float)


def level(values):
    """Sum the eight estimated exceedance probabilities for an expected level."""
    if values.ndim == 1:
        return values
    return np.clip(values, 0.0, 1.0).sum(1)


def prediction(score, probs):
    return dict(
        continuous=float(1 + score / 2), score=float(1 + np.rint(score) / 2), probs=probs.tolist()
    )
