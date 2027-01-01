import shutil
from pathlib import Path

import numpy as np
import pytest

from is_core_ordinal import TheoryScorer

CACHE = Path(__file__).resolve().parents[1] / "examples/sample_features"


def test_batch(fitted, articles):
    scorer = TheoryScorer.from_pretrained(fitted / "weights")
    batch = scorer.predict_batch(articles, features=CACHE)
    for row, pred in zip(articles, batch, strict=True):
        single = scorer.predict(row["key"], row["text"], features=CACHE)
        assert single["review"] == pred["review"]
        for dim in ("te", "ta"):
            assert single[dim]["score"] in np.arange(1, 5.5, 0.5)
            assert single[dim]["score"] == pred[dim]["score"]
            np.testing.assert_allclose(single[dim]["probs"], pred[dim]["probs"], atol=1e-9)
            np.testing.assert_allclose(sum(single[dim]["probs"]), 1)
    with pytest.raises(ValueError, match="training paper"):
        scorer.predict("Study2", "Novel content", features=CACHE)
    with pytest.raises(ValueError, match="labels"):
        scorer.predict_batch([dict(articles[0], te=4)], features=CACHE)


def test_checksum(fitted, tmp_path):
    target = tmp_path / "weights"
    shutil.copytree(fitted / "weights", target)
    (target / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        TheoryScorer(target)
