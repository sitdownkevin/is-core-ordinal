"""Centered linear kernels and weighted least squares with a free intercept."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import issparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from ..features.linguistic import clean


def common_words(counts, prevalence):
    """Use the training papers' document frequencies for both filters and weights."""
    present = counts.sign().astype(float)
    frequent = prevalence >= 0.55
    groups = {
        "frequent": present[:, frequent].multiply(np.sqrt(prevalence[frequent])),
        "vocabulary": present[:, prevalence >= 0.11],
    }
    return {name: normalize(x) if x.shape[1] else x.tocsr() for name, x in groups.items()}


def word_counts(rows, min_df=1):
    counter = CountVectorizer(min_df=min_df)
    counts = counter.fit_transform(clean(r["text"]) for r in rows)
    return counter, counts


def fit_state(raw, counts, names):
    prevalence = np.asarray((counts > 0).sum(0)).ravel() / counts.shape[0]
    scales = {}
    for name in names:
        values = raw[name].astype(float)
        if name.startswith("prior") and name != "prior_logits":
            scale = 1.0
        elif values.shape[1] == 5120:
            # Partial variance scaling for TE and centered cosine similarity for TA.
            scale = np.sqrt(np.maximum(values.std(0), 1e-7)) if name.startswith("te_") else 1.0
        else:
            scale = np.maximum(values.std(0), 1.0e-6)
        scales[name] = (values.mean(0), scale)
    return dict(prevalence=prevalence, scales=scales)


def blocks(state, raw, counts):
    result = common_words(counts, state["prevalence"])
    for name, (mean, scale) in state["scales"].items():
        x = (raw[name] - mean) / scale
        result[name] = normalize(x) if x.shape[1] in (4096, 5120) else x
    return result


def apply(head, features):
    return head["intercept"] + sum(features[k] @ v for k, v in head["coef"].items())


def coefficients(features, dual, offset, weights, spread):
    coef = {k: (features[k].T @ dual) * (weight / spread[k]) for k, weight in weights.items()}
    intercept = offset - sum((features[k] @ w).mean(0) for k, w in coef.items())
    return dict(coef=coef, intercept=intercept)


def gram_matrices(blocks):
    kernels, spread = {}, {}
    for name, block in blocks.items():
        matrix = block @ block.T
        if issparse(matrix):
            matrix = matrix.toarray()
        matrix -= matrix.mean(0)
        matrix -= matrix.mean(1, keepdims=True)
        variance = max(1e-12, np.diag(matrix).mean())
        kernels[name] = matrix / variance
        spread[name] = variance
    return kernels, spread


def solve_ridge(kernel, y, alpha, weights=None):
    """Solve weighted kernel ridge with a free intercept. Hold weights fixed for LOO."""
    unit = np.eye(len(y))
    if weights is not None:
        if weights.shape != (len(y),) or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Expected one positive finite weight per training paper")
        unit[np.diag_indices_from(unit)] = 1 / weights
    inverse = cho_solve(cho_factor(kernel + alpha * unit), np.eye(len(y)))
    v = inverse.sum(0)
    projection = inverse - np.outer(v, v) / v.sum()
    dual = projection @ y
    diagonal = np.diag(projection)
    if y.ndim == 2:
        diagonal = diagonal[:, None]
    loo = y - dual / diagonal
    return dual, loo, (v @ y) / v.sum()
