"""Fit the two ordinal models and the auxiliary review estimator."""

from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from ..artifacts import save_bundle
from ..data.dataset import DIMS
from ..data.partition import partition, subset
from ..models import kernel_ridge as kernel
from ..models import review, theory_application, theory_extension
from .selection import select


def labels(rows):
    return {d: np.asarray([r[d] for r in rows]) for d in DIMS}


def train(rows, data, config, output):
    config = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    for key in ("ta_alpha", "te_alpha"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError("Ridge penalties must be positive")
    pilot, pool = partition(rows, config["pilot_fold"])
    minimum = config["min_document_frequency"]
    with threadpool_limits(limits=1):
        initial = [rows[i] for i in pilot]
        counter, counts = kernel.word_counts(initial, min_df=minimum)
        screen = review.fit(subset(data, pilot), counts, labels(initial))
        screen["counter"] = counter
        candidates = [{"key": rows[i]["key"], "text": rows[i]["text"]} for i in pool]
        acquired, threshold = select(
            screen, candidates, subset(data, pool), config["reserve_fraction"]
        )
        indices = np.r_[pilot, pool[acquired]]
        selected = [rows[i] for i in indices]
        y = labels(selected)
        features = subset(data, indices)
        counter, counts = kernel.word_counts(selected, min_df=minimum)
        model = dict(
            counter=counter,
            te=theory_extension.fit(features, counts, y["te"], config["te_alpha"]),
            ta=theory_application.fit(features, counts, y["ta"], config["ta_alpha"]),
        )
    training = dict(settings=config, documents={r["key"]: r["sha256"] for r in selected})
    save_bundle(output, model, screen, threshold, training=training)
