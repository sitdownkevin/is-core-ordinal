"""Refit the ordinal models and optionally export the evaluation archive."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import yaml

from ..artifacts import FILES, write_json
from ..data.dataset import DIMS, document, papers
from ..data.partition import partition, subset
from ..features.extraction import load_features
from ..features.linguistic import clean
from ..inference.scorer import TheoryScorer
from ..training.pilot import pilot_estimates, reserve
from ..training.trainer import train
from .archive import group_reference, reproduce
from .metrics import agreement, levels


def export_fold(folder, rows, data, fold, settings, weights, scorer):
    """Shuffle candidate positions and restrict final inputs to the reserved articles."""
    pool, pilot = partition(rows, fold)
    np.random.default_rng().shuffle(pool)
    estimates = pilot_estimates(
        [rows[i] for i in pilot],
        subset(data, pilot),
        [document(rows[i]) for i in pool],
        subset(data, pool),
        min_df=settings["min_document_frequency"],
    )
    positions = reserve(estimates, settings["reserve_fraction"])
    indices = pool[positions]
    reserved = {r["key"] for r in rows if r["key"] not in scorer.trained}
    if {rows[i]["key"] for i in indices} != reserved:
        raise ValueError("Shuffling changed the evaluation group")

    destination = folder / "weights"
    destination.mkdir(parents=True)
    for filename in (*FILES, "manifest.json"):
        (destination / filename).write_bytes((weights / filename).read_bytes())
    np.savez_compressed(folder / "pilot.npz", **estimates)
    counts = scorer.model["counter"].transform(clean(rows[i]["text"]) for i in indices)
    np.savez_compressed(
        folder / "inputs.npz",
        positions=positions,
        presence=counts.astype(bool).toarray(),
        **subset(data, indices),
    )
    return [rows[i] for i in indices]


def export_archive(folder, output, fraction, groups, expected):
    """Publish only the numerical files after checking equivalence to individual scoring."""
    write_json(folder / "reference.json", groups)
    write_json(folder / "protocol.json", dict(reserve_fraction=fraction))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as work:
        path = Path(work) / "evaluation.zip"
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            for item in sorted(folder.rglob("*")):
                if item.is_file():
                    archive.write(item, item.relative_to(folder))
        evaluated, total, scores = reproduce(path, include_consistency=True)
        if (evaluated, total) != expected[:2]:
            raise ValueError("Export changed the evaluation population")
        for dim in DIMS:
            original = expected[2][dim]
            np.testing.assert_allclose(scores[dim]["qwk"], original["qwk"], atol=1e-12, rtol=0)
            if scores[dim]["within"] != original["within"]:
                raise ValueError(f"Export changed the {dim.upper()} consistency rates")
        path.replace(output)


def refit(source, features, config, export=None, *, include_consistency=False):
    rows = papers(source, training=True)
    folds = {row.get("inner") for row in rows}
    if None in folds or len(folds) != 3:
        raise ValueError("Assign every development article to one of three folds")
    data = load_features(rows, features)
    settings = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    pairs = []
    with TemporaryDirectory() as directory:
        root = Path(directory)
        public = root / "evaluation"
        for index, fold in enumerate(sorted(folds)):
            weights = root / f"fit{index}"
            train(rows, data, config, weights, candidate_fold=fold)
            scorer = TheoryScorer.from_pretrained(weights)
            reserved = [row for row in rows if row["key"] not in scorer.trained]
            if not reserved or any(row["inner"] != fold for row in reserved):
                raise ValueError("Expected reserved articles from the current candidate fold")
            if export:
                reserved = export_fold(
                    public / f"fold{index}", rows, data, fold, settings, weights, scorer
                )
            predictions = scorer.predict_batch([document(r) for r in reserved], features=features)
            pairs.extend(zip(reserved, predictions, strict=True))

        scores, groups = {}, {}
        for dim in DIMS:
            human = [1 + row[dim] / 2 for row, _ in pairs]
            predicted = [prediction[dim]["score"] for _, prediction in pairs]
            metrics = agreement(human, predicted)
            scores[dim] = dict(qwk=metrics["qwk"], within=metrics["within"])
            if export:
                groups[dim] = group_reference(levels(human), levels(predicted))

        if export:
            expected = (len(pairs), len(rows), scores)
            export_archive(public, Path(export), settings["reserve_fraction"], groups, expected)
        if not include_consistency:
            scores = {dim: metrics["qwk"] for dim, metrics in scores.items()}
        return len(pairs), len(rows), scores
