import pytest

from is_core_ordinal.data.dataset import document, papers, save_records
from is_core_ordinal.data.preprocessing import prepare


def test_records(tmp_path, articles):
    path = tmp_path / "papers.jsonl.gz"
    save_records(path, articles)
    assert papers(path) == articles
    save_records(path, [articles[0], articles[0]])
    with pytest.raises(ValueError, match="duplicate"):
        papers(path)


def test_identity():
    assert (
        prepare("Subject", "Theory and evidence.\nReferences\nSource")
        == "# Subject\n\nTheory and evidence."
    )
    with pytest.raises(ValueError):
        document({"key": "../x", "text": "Paper"})
    with pytest.raises(ValueError):
        document({"key": "X", "text": "Paper", "sha256": "changed"})
