import json

import numpy as np
import pytest

from is_core_ordinal.artifacts import load_bundle
from is_core_ordinal.models.ordinal import boundaries, level
from is_core_ordinal.training.selection import select


def test_boundaries():
    ratings = np.arange(9)
    np.testing.assert_allclose(level(boundaries(ratings)), ratings)


def test_training_membership(fitted):
    path = fitted / "weights"
    local = json.loads((path / "training.local.json").read_text())
    selected = local["documents"]
    assert len(selected) == 37
    assert all(f"Study{i}" in selected for i in range(2, 45, 3))
    model, screen, threshold = load_bundle(path)
    assert np.isfinite(threshold)
    assert "trained" not in model
    assert "trained" not in screen
    with pytest.raises(ValueError, match="unlabeled"):
        select(screen, [{"ta": 1}], {}, 0.25)
