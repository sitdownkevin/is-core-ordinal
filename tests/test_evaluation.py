import numpy as np
import pytest

from is_core_ordinal.data.dataset import save_records
from is_core_ordinal.evaluation.archive import group_reference, grouped_agreement, grouped_kappa
from is_core_ordinal.evaluation.metrics import agreement
from is_core_ordinal.evaluation.report import evaluate


def test_agreement():
    metrics = agreement([1, 2, 3], [1, 2.5, 5], samples=30)
    assert metrics["confusion"][2][3] == 1
    assert metrics["within"]["0.5"] == pytest.approx(2 / 3)
    assert metrics["within"]["2.0"] == 1
    assert agreement([1, 1], [1, 1], samples=5)["qwk"] is None
    with pytest.raises(ValueError):
        agreement([1.1], [2])


def test_grouped_agreement_uses_recomputed_model_ratings():
    truth = np.array([0, 3, 8, 2, 7, 4])
    predictions = np.array([1, 5, 7, 1, 7, 5])
    groups = group_reference(truth, predictions)
    for grades in (predictions, 8 - predictions):
        individual = agreement(1 + truth / 2, 1 + grades / 2, samples=5)
        assert grouped_kappa(grades, groups) == pytest.approx(individual["qwk"])
    with pytest.raises(ValueError, match="partition"):
        grouped_kappa(predictions, groups[:-1])
    predictions[0] += 1
    with pytest.raises(ValueError, match="diverged"):
        grouped_kappa(predictions, groups)
    with pytest.raises(ValueError, match="disclose"):
        group_reference(truth, truth)


def test_grouped_consistency_counts_repeated_ratings_and_includes_boundaries():
    truth = np.array([1, 1, 2, 3, 4, 5, 6, 7])
    predictions = np.zeros_like(truth)
    metrics = grouped_agreement(predictions, group_reference(truth, predictions))
    assert metrics["within"] == {
        "0.5": 2 / 8,
        "1.0": 3 / 8,
        "1.5": 4 / 8,
        "2.0": 5 / 8,
        "2.5": 6 / 8,
        "3.0": 7 / 8,
    }
    individual = agreement(1 + truth / 2, 1 + predictions / 2, samples=5)
    assert metrics["within"] == individual["within"]


def test_reports(tmp_path):
    ref = tmp_path / "human.jsonl"
    pred = tmp_path / "model.jsonl"
    out = tmp_path / "report"
    truth = [dict(key=str(i), ta=i, te=i) for i in [1, 3, 5]]
    save_records(ref, truth)
    save_records(
        pred,
        [
            dict(key=r["key"], ta=dict(score=r["ta"]), te=dict(score=r["te"]))
            for r in reversed(truth)
        ],
    )
    result = evaluate(ref, pred, out, samples=20)
    assert result["ta"]["n"] == 3
    assert result["te"]["qwk"] == 1
    assert (out / "confusion_matrix_ta.pdf").is_file()
    assert (out / "confusion_matrix_te.png").is_file()
    save_records(ref, truth[:2])
    with pytest.raises(ValueError, match="keys"):
        evaluate(ref, pred, out)
