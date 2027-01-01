"""File-based prediction using either article texts or stored representations."""

from ..data.dataset import papers, save_records
from .scorer import TheoryScorer


def predict(source, weights, config, features, output):
    scorer = TheoryScorer.from_pretrained(weights, config=config)
    records = scorer.predict_batch(papers(source), features=features)
    save_records(output, records)
