"""Theory extension with prior-work evidence and difficulty-weighted estimation."""

import numpy as np

from . import kernel_ridge as kernel
from .calibration import calibration
from .ordinal import boundaries, level

PILOT = {"te": 1.0, "frequent": 0.25, "te_mean_31": 0.1, "te_mean_47": 0.1}
INTERACTIONS = {"support": 0.1, "prior_logits": 0.25, "entailment": 0.15}
WEIGHTS = {**PILOT, "support": 0.025, "prior1": 0.01, "prior3": 0.01, "prior4": 0.01}


def features(state, data, counts):
    result = kernel.blocks(state, data, counts)
    for key in INTERACTIONS:
        product = result["te"][:, :, None] * result[key][:, None, :]
        result[key + "_product"] = product.reshape(len(product), -1)
    return result


def fit(data, counts, y, alpha):
    names = [*INTERACTIONS, "te", "te_mean_31", "te_mean_47", "prior1", "prior3", "prior4"]
    state = kernel.fit_state(data, counts, names)
    blocks = features(state, data, counts)
    grams, spread = kernel.gram_matrices(blocks)
    weights = WEIGHTS.copy()
    for name, weight in INTERACTIONS.items():
        interaction = name + "_product"
        weights[interaction] = weight * spread[interaction] / (spread["te"] * spread[name])
    matrix = sum(w * grams[k] for k, w in weights.items())
    target = boundaries(y)
    dual, loo, _ = kernel.solve_ridge(matrix, target, alpha)
    offset = target.mean(0)
    # Reweight the four boundaries below the midpoint using out-of-sample residuals.
    error = np.abs(level(loo) - y)
    difficulty = 1 + error / max(y.std(), 1.0e-8)
    dual[:, :4], loo[:, :4], offset[:4] = kernel.solve_ridge(
        matrix, target[:, :4], alpha, difficulty / difficulty.mean()
    )
    params = kernel.coefficients(blocks, dual, offset, weights, spread)
    return dict(**params, calibration=calibration(level(loo), y), **state)


def predict(head, data, counts):
    return kernel.apply(head, features(head, data, counts))
