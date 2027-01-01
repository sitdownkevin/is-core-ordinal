"""Score unseen documents independently of the training corpus."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..artifacts import load_bundle
from ..data.dataset import document
from ..features.extraction import extract, load_features
from ..features.linguistic import clean
from ..models import review, theory_application, theory_extension
from ..models.calibration import grade
from ..models.ordinal import level, prediction


class TheoryScorer:
    """A pair of ordinal estimators and a recommendation for human review."""

    def __init__(self, weights, config=None):
        self.model, self.screen, self.threshold = load_bundle(weights)
        self.config = config
        manifest = Path(weights) / "training.local.json"
        self.trained = {}
        if manifest.exists():
            self.trained = json.loads(manifest.read_text(encoding="utf-8"))["documents"]

    @classmethod
    def from_pretrained(cls, path, config=None):
        return cls(path, config)

    def predict(self, key, text, *, features=None):
        return self.predict_batch([{"key": key, "text": text}], features=features)[0]

    def predict_batch(self, records, *, features=None):
        records = list(records)
        if any({"ta", "te", "inner"} & row.keys() for row in records):
            raise ValueError("Remove training labels before inference")
        rows = [document(row) for row in records]
        if not rows or len({r["key"] for r in rows}) != len(rows):
            raise ValueError("Expected a nonempty batch with distinct keys")
        known = set(self.trained.values())
        if any(r["key"] in self.trained or r["sha256"] in known for r in rows):
            raise ValueError("A training paper was supplied for prediction")
        if features is None:
            if self.config is None:
                raise ValueError("Provide cached features or a backbone configuration")
            with TemporaryDirectory() as folder:
                extract(rows, folder, self.config)
                data = load_features(rows, folder)
        else:
            data = load_features(rows, features)
        return self._score(rows, data)

    def _score(self, rows, data):
        texts = [clean(row["text"]) for row in rows]
        counts = self.model["counter"].transform(texts)
        results = [dict(key=row["key"], sha256=row["sha256"]) for row in rows]
        for dim, estimator in (("te", theory_extension), ("ta", theory_application)):
            head = self.model[dim]
            values = estimator.predict(head, data, counts)
            scores, probs = grade(level(values), head["calibration"])
            for result, score, distribution in zip(results, scores, probs, strict=True):
                result[dim] = prediction(score, distribution)
        priority = review.priority(self.screen, data, self.screen["counter"].transform(texts))
        for result, value in zip(results, priority, strict=True):
            result.update(priority=float(value), review=bool(value < self.threshold))
        return results
