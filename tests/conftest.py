"""All tests operate on fictional texts and artificial labels."""

from pathlib import Path

import numpy as np
import pytest

from is_core_ordinal.data.dataset import document, papers
from is_core_ordinal.features.extraction import SHAPES, write_stage
from is_core_ordinal.features.representation import assemble
from is_core_ordinal.training.trainer import train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def articles():
    return papers(ROOT / "examples/sample_papers.jsonl")


@pytest.fixture(scope="session")
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp("ordinal")
    rng = np.random.default_rng(7)
    rows = []
    for i in range(45):
        row = document(
            {
                "key": f"Study{i}",
                "text": f"Theory and prediction in study {i} "
                + ("prior evidence" if i % 2 else "conceptual model"),
            }
        )
        rows.append(dict(**row, ta=i % 8, te=i % 7, inner=i % 3))
    values = {}
    for stage, shapes in SHAPES.items():
        arrays = {k: rng.random((len(rows), *shape)) for k, shape in shapes.items()}
        values.update(arrays)
        write_stage(rows[0], root / "features", stage, {k: v[0] for k, v in arrays.items()})
    train(rows, assemble(values), ROOT / "configs/default.yaml", root / "weights")
    return root
