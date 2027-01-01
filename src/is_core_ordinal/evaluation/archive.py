"""Compute pooled agreement from frozen numerical inputs and grouped references."""

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import cohen_kappa_score

from ..artifacts import FILES
from ..data.dataset import DIMS
from ..inference.scorer import TheoryScorer
from ..training.pilot import reserve
from .metrics import consistency, levels


def group_reference(truth, predictions):
    """Pool human counts across all articles receiving the same discrete model rating."""
    groups = []
    for score in np.unique(predictions):
        members = np.flatnonzero(predictions == score)
        counts = np.bincount(truth[members], minlength=9)
        if np.count_nonzero(counts) < 2:
            raise ValueError("A group would disclose individual human ratings")
        groups.append(dict(members=members.tolist(), counts=counts.tolist()))
    return sorted(groups, key=lambda group: group["members"][0])


def grouped_agreement(predictions, groups):
    """Recover joint counts when each reference group has a single predicted grade."""
    members = [index for group in groups for index in group["members"]]
    if sorted(members) != list(range(len(predictions))):
        raise ValueError("Reference groups must partition the evaluated articles")

    joint = np.zeros((9, 9), dtype=int)
    for group in groups:
        indices = group["members"]
        counts = np.asarray(group["counts"])
        if counts.shape != (9,) or counts.dtype.kind not in "iu" or np.any(counts < 0):
            raise ValueError("Invalid human rating frequencies")
        if not indices or counts.sum() != len(indices):
            raise ValueError("Reference counts differ from group size")
        grades = np.unique(predictions[indices])
        if len(grades) != 1:
            raise ValueError("Predictions diverged within a group. Individual references required.")
        joint[:, grades[0]] += counts

    human, model = np.nonzero(joint)
    frequencies = joint[human, model]
    qwk = None
    if np.unique([human, model]).size > 1:
        qwk = float(
            cohen_kappa_score(
                human, model, labels=range(9), weights="quadratic", sample_weight=frequencies
            )
        )
    within = consistency((model - human) / 2, counts=frequencies)
    return dict(qwk=qwk, within=within)


def grouped_kappa(predictions, groups):
    return grouped_agreement(predictions, groups)["qwk"]


def score_fold(archive, fold, fraction):
    prefix = f"fold{fold}/"
    with np.load(BytesIO(archive.read(prefix + "pilot.npz")), allow_pickle=False) as pilot:
        pool_size = len(pilot["ta"])
        positions = reserve(pilot, fraction)
    with np.load(BytesIO(archive.read(prefix + "inputs.npz")), allow_pickle=False) as inputs:
        if not np.array_equal(positions, inputs["positions"]):
            raise ValueError("Recomputed positions differ from the archived feature rows")
        counts = csr_matrix(inputs["presence"], dtype=float)
        data = {k: inputs[k] for k in inputs.files if k not in ("positions", "presence")}
    if counts.shape[0] != len(positions) or any(len(x) != len(positions) for x in data.values()):
        raise ValueError("Feature rows differ from the number of evaluated articles")
    with TemporaryDirectory() as folder:
        for name in (*FILES, "manifest.json"):
            (Path(folder) / name).write_bytes(archive.read(prefix + "weights/" + name))
        scorer = TheoryScorer.from_pretrained(folder)
        return pool_size, scorer.score_features(data, counts)


def reproduce(path, *, include_consistency=False):
    """Rank all candidates, score the reserved articles, then evaluate pooled agreement."""
    total = 0
    predictions = []
    with ZipFile(path) as archive:
        protocol = json.loads(archive.read("protocol.json"))
        for fold in range(3):
            pool_size, results = score_fold(archive, fold, protocol["reserve_fraction"])
            total += pool_size
            predictions.extend(results)
        reference = json.loads(archive.read("reference.json"))
    scores = {}
    for dim in DIMS:
        predicted = levels([row[dim]["score"] for row in predictions])
        metrics = grouped_agreement(predicted, reference[dim])
        scores[dim] = metrics if include_consistency else metrics["qwk"]
    return len(predictions), total, scores
