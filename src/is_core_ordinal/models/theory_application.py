"""Theory application with boundary-specific contrasts of rubric support."""

import numpy as np

from . import kernel_ridge as kernel
from .calibration import calibration
from .ordinal import boundaries, level

PILOT = {
    "te": 0.5,
    "ta": 0.5,
    "evidence": 0.25,
    "vocabulary": 8.0,
    **{f"ta_last_{i}": 2.0 for i in (31, 47, 55, 63)},
    **{f"ta_mean_{i}": 4.0 for i in (31, 47)},
}
WEIGHTS = {**PILOT, "vocabulary": 18.0}
CONTRAST = 4.0


def fit(data, counts, y, alpha):
    state = kernel.fit_state(data, counts, [k for k in WEIGHTS if k != "vocabulary"])
    features = kernel.blocks(state, data, counts)
    kernels, spread = kernel.gram_matrices(features)
    base = sum(weight * kernels[key] for key, weight in WEIGHTS.items())
    target = boundaries(y)
    odds = data["odds"]
    means = odds.mean(0)
    scales = np.maximum(odds.std(0), 1.0e-7)
    standardized = (odds - means) / scales
    dual = np.zeros_like(target)
    loo = np.zeros_like(target)
    contrast_coef = []
    for j in range(8):
        x = standardized[:, j]
        additional, spread_j = kernel.gram_matrices({"odds": x})
        matrix = base + CONTRAST * additional["odds"]
        dual[:, j], loo[:, j], _ = kernel.solve_ridge(matrix, target[:, j], alpha)
        contrast_coef.append((x.T @ dual[:, j]) * (CONTRAST / spread_j["odds"]))
    params = kernel.coefficients(features, dual, target.mean(0), WEIGHTS, spread)
    return dict(
        **params,
        means=means,
        deviations=scales,
        calibration=calibration(level(loo), y),
        contrast_coef=np.stack(contrast_coef),
        **state,
    )


def predict(head, data, counts):
    standardized = (data["odds"] - head["means"]) / head["deviations"]
    adjustment = (standardized * head["contrast_coef"]).sum(2)
    return kernel.apply(head, kernel.blocks(head, data, counts)) + adjustment
