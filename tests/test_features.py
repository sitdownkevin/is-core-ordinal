from pathlib import Path

import pytest

from is_core_ordinal.features.extraction import load_features, read_stage
from is_core_ordinal.features.linguistic import analyze
from is_core_ordinal.features.passages import passages
from is_core_ordinal.features.prior_work import extract, history_prompt

CACHE = Path(__file__).resolve().parents[1] / "examples/sample_features"


def test_features(articles):
    data = load_features(articles, CACHE)
    assert data["odds"].shape == (2, 8, 3)
    assert data["evidence"].shape == (2, 72)
    assert data["entailment"].shape == (2, 6)
    text = articles[0]["text"]
    assert len(analyze(text)["stats"]) == 23
    assert "H1" in history_prompt(extract(text))
    for piece in passages(text, "ta"):
        assert text.startswith(piece["text"], piece["start"])


def test_stale_cache(articles):
    with pytest.raises(ValueError, match="Incompatible cache"):
        read_stage(dict(articles[0], sha256="wrong"), CACHE, "rubric")
