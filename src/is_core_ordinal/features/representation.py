"""Transform frozen model outputs into features shared by training and inference."""

import numpy as np
from scipy.special import logsumexp, softmax

from ..data.dataset import DIMS
from ..models.calibration import LEVELS


def confidence(logits):
    """Recover relative support even when a rubric decision has saturated."""
    expected = [softmax(logits / temp, axis=1) @ LEVELS for temp in (1, 3, 7, 20)]
    low = np.logaddexp.reduce(logits[:, :3], axis=1) - np.logaddexp.reduce(logits[:, 4:], axis=1)
    high = logits[:, 8] - logits[:, 6]
    return np.column_stack([*expected, low, high])


def contrasts(ratings, passages):
    """Contrast the five whole-point anchors on either side of each rating threshold."""
    logp = np.log(np.maximum(ratings, 1.0e-20))
    logits = np.stack([logp[:, :9], logp[:, 30:39], passages.astype(float)], axis=1)
    anchors = np.arange(0, 9, 2)
    odds = [
        logsumexp(logits[:, :, anchors[anchors > j]], axis=-1)
        - logsumexp(logits[:, :, anchors[anchors <= j]], axis=-1)
        for j in range(8)
    ]
    return np.stack(odds, axis=1)


def assemble(raw):
    data = {k: v for k, v in raw.items() if k.startswith(("ta_last_", "te_mean_", "ta_mean_"))}
    evidence = [raw["statistics"]]
    for dim in DIMS:
        values = raw[dim + "_rubric"].astype(float)
        logp = np.log(np.maximum(values, 1e-20))
        data[dim] = np.column_stack((confidence(logp[:, :9]), confidence(logp[:, 30:39])))
        evidence.extend([values[:, 9:30], values[:, 39:]])
    data["evidence"] = np.column_stack(evidence)
    data["odds"] = contrasts(raw["ta_rubric"], raw["passage_logits"])
    data["support"] = raw["te_rubric"][:, 9:30:3]
    for i in (1, 3, 4):
        data[f"prior{i}"] = raw[f"prior{i}"].astype(float)
    for name in ("prior_logits", "entailment"):
        logits = raw[name].astype(float)
        data[name] = (logits - logits.mean(-1, keepdims=True)).reshape(len(logits), -1)
    return data
