"""Agreement between half-point model scores and human reference ratings."""

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .bootstrap import interval

DEFAULT_TOLERANCES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def levels(ratings):
    if any(isinstance(r, bool) or not isinstance(r, (int, float)) for r in ratings):
        raise ValueError("Ratings must be numeric")
    indices = 2 * np.asarray(ratings) - 2
    if not len(indices) or not np.isin(indices, np.arange(9)).all():
        raise ValueError("Use ratings from 1 to 5 in increments of 0.5")
    return indices.astype(int)


def consistency(errors, tolerances=DEFAULT_TOLERANCES, *, counts=None):
    """Compute inclusive agreement rates from point errors or their frequencies."""
    absolute = np.abs(errors)
    return {str(float(t)): float(np.average(absolute <= t, weights=counts)) for t in tolerances}


def agreement(reference, predicted, *, tolerances=DEFAULT_TOLERANCES, samples=5000, seed=0):
    truth, estimates = levels(reference), levels(predicted)
    if truth.shape != estimates.shape:
        raise ValueError("Pair ratings by paper")
    if not all(np.isfinite(t) and 0 <= t <= 4 for t in tolerances):
        raise ValueError("Tolerances must be between zero and four rating points")
    errors = (estimates - truth) / 2
    scores = {}
    for name, weights in (("qwk", "quadratic"), ("linear", "linear"), ("unweighted", None)):
        scores[name] = (
            None
            if np.unique([truth, estimates]).size == 1
            else float(cohen_kappa_score(truth, estimates, labels=range(9), weights=weights))
        )
    return dict(
        n=len(errors),
        **scores,
        ci95=interval(truth, estimates, samples=samples, seed=seed),
        exact=float(np.mean(errors == 0)),
        within=consistency(errors, tolerances),
        mae=float(abs(errors).mean()),
        bias=float(errors.mean()),
        confusion=confusion_matrix(truth, estimates, labels=range(9)).tolist(),
    )
