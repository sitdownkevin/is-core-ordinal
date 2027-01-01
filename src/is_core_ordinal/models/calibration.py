"""Calibrate the ordinal expectation and approximate the residual distribution."""

import numpy as np

LEVELS = np.arange(9)


def grade(values, calibration):
    """Convert continuous scores to distributions using development residuals."""
    center, slope, offset, residual = calibration
    calibrated = np.clip((values - center) * slope + offset, 0, 8)
    expected = np.clip(calibrated[:, None] + residual, 0, 8)
    votes = np.maximum(0.0, 1 - abs(expected[:, :, None] - LEVELS)).mean(axis=1)
    return calibrated, votes


def calibration(pred, y):
    mean = pred.mean()
    slope = y.std() / max(pred.std(), 1e-6)
    offset = y.mean()
    residuals = y - np.clip((pred - mean) * slope + offset, 0, 8)
    quantiles = np.quantile(residuals, (np.arange(100) + 0.5) / 100.0)
    return mean, slope, offset, quantiles
