import json

import numpy as np
import pytest

from is_core_ordinal.artifacts import load_bundle
from is_core_ordinal.models.ordinal import boundaries, level
from is_core_ordinal.training.pilot import acquire


def test_boundaries():
    ratings = np.arange(9)
    np.testing.assert_allclose(level(boundaries(ratings)), ratings)


def test_training_membership(fitted):
    path = fitted / "weights"
    local = json.loads((path / "training.local.json").read_text())
    training_keys = local["documents"]
    assert len(training_keys) == 37
    assert all(f"Study{i}" in training_keys for i in range(2, 45, 3))
    model = load_bundle(path)
    assert set(model) == {"te", "ta", "counter"}
    assert {p.name for p in path.glob("*.npz")} == {"scorer.npz"}
    assert set(json.loads((path / "vocabulary.json").read_text())) == {"scorer"}
    assert set(json.loads((path / "config.json").read_text())) == {"feature_version"}
    assert "trained" not in model


def test_candidate_labels_rejected():
    with pytest.raises(ValueError, match="unlabeled"):
        acquire([], {}, [{"ta": 1}], {}, min_df=1, reserve_fraction=0.25)
