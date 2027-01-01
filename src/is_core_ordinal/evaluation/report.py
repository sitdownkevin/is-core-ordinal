"""Evaluate a complete prediction set and write machine-readable and tabular reports."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from ..artifacts import write_json
from ..data.dataset import DIMS, read_records
from .confusion_matrix import plot
from .metrics import agreement


def table(results):
    rows = []
    for dim, metrics in results.items():
        row = {"Dimension": dim.upper(), "N": metrics["n"], "QWK": metrics["qwk"]}
        low, high = metrics["ci95"] or (None, None)
        row.update(
            {
                "Lower 95%": low,
                "Upper 95%": high,
                "Linear kappa": metrics["linear"],
                "Unweighted kappa": metrics["unweighted"],
                "Exact": metrics["exact"],
            }
        )
        row.update({f"Error ≤ {t}": value for t, value in metrics["within"].items()})
        row.update(MAE=metrics["mae"], Bias=metrics["bias"])
        rows.append(row)
    return rows


def evaluate(reference, predictions, output, **options):
    reference = {r["key"]: r for r in read_records(reference)}
    predictions = list(read_records(predictions))
    if {p["key"] for p in predictions} != reference.keys():
        raise ValueError("Reference and prediction keys must match exactly")
    for p in predictions:
        r = reference[p["key"]]
        if "sha256" in r and p.get("sha256") != r["sha256"]:
            raise ValueError("Document checksum mismatch")
    metrics = {}
    for dim in DIMS:
        truth = [reference[p["key"]][dim] for p in predictions]
        metrics[dim] = agreement(truth, [p[dim]["score"] for p in predictions], **options)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        folder = Path(work)
        write_json(folder / "metrics.json", metrics)
        for dim in DIMS:
            plot(metrics[dim]["confusion"], dim, folder)
        rows = table(metrics)
        with (folder / "agreement.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        lines = [
            "# Agreement with human ratings",
            "",
            " | ".join(rows[0]),
            " | ".join(["---"] * len(rows[0])),
        ]
        for row in rows:
            cells = [
                "undefined" if x is None else f"{x:.4f}" if isinstance(x, float) else str(x)
                for x in row.values()
            ]
            lines.append(" | ".join(cells))
        lines.extend(
            [
                "",
                "Agreement is expressed as a proportion. The interval refers to quadratic weighted kappa.",
                "",
            ]
        )
        (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
        output.mkdir(exist_ok=True)
        for path in folder.iterdir():
            path.replace(output / path.name)
    return metrics
