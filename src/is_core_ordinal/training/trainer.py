"""Fit the two ordinal models on the training articles."""

from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from ..artifacts import save_bundle
from ..data.dataset import DIMS
from ..data.partition import partition, subset
from ..models import kernel_ridge as kernel
from ..models import theory_application, theory_extension
from .pilot import acquire


def labels(rows):
    return {d: np.asarray([r[d] for r in rows]) for d in DIMS}


def train(rows, data, config, output, *, candidate_fold=None):
    """Use the configured pilot or reserve one fold as the entire candidate pool."""
    config = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    for key in ("ta_alpha", "te_alpha"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError("Ridge penalties must be positive")
    if candidate_fold is None:
        pilot, pool = partition(rows, config["pilot_fold"])
    else:
        pool, pilot = partition(rows, candidate_fold)
        config.pop("pilot_fold", None)
        config["candidate_fold"] = candidate_fold
    minimum = config["min_document_frequency"]
    with threadpool_limits(limits=1):
        initial = [rows[i] for i in pilot]
        candidates = [{"key": rows[i]["key"], "text": rows[i]["text"]} for i in pool]
        acquired = acquire(
            initial,
            subset(data, pilot),
            candidates,
            subset(data, pool),
            min_df=minimum,
            reserve_fraction=config["reserve_fraction"],
        )
        indices = np.r_[pilot, pool[acquired]]
        training_rows = [rows[i] for i in indices]
        y = labels(training_rows)
        features = subset(data, indices)
        counter, counts = kernel.word_counts(training_rows, min_df=minimum)
        model = dict(
            counter=counter,
            te=theory_extension.fit(features, counts, y["te"], config["te_alpha"]),
            ta=theory_application.fit(features, counts, y["ta"], config["ta_alpha"]),
        )
    training = dict(settings=config, documents={r["key"]: r["sha256"] for r in training_rows})
    save_bundle(output, model, training=training)
