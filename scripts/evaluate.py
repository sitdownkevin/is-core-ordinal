"""Evaluate agreement between ordinal estimates and human ratings."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from threadpoolctl import threadpool_limits

from is_core_ordinal.artifacts import checksum
from is_core_ordinal.evaluation.archive import reproduce
from is_core_ordinal.evaluation.metrics import DEFAULT_TOLERANCES

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "is-core-ordinal-evaluation-v1.zip"
RELEASE = "https://github.com/sitdownkevin/is-core-ordinal/releases/download/evaluation-v1"


def release_data():
    target = ROOT / "data" / ARCHIVE
    expected = (ROOT / "configs/evaluation.sha256").read_text(encoding="ascii").split()[0]
    if target.exists():
        if checksum(target) != expected:
            raise ValueError(f"Checksum mismatch. Move {target} aside before downloading again.")
        return target

    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        path = Path(folder) / ARCHIVE
        with urlopen(f"{RELEASE}/{ARCHIVE}", timeout=120) as response, path.open("wb") as stream:
            copyfileobj(response, stream)
        if checksum(path) != expected:
            raise ValueError("Evaluation archive checksum mismatch")
        path.replace(target)
    return target


def report(scores):
    ta, te = scores["ta"], scores["te"]
    kappas = ["undefined" if k is None else f"{k:.4f}" for k in (ta["qwk"], te["qwk"])]
    lines = [
        "| Metric | TA | TE |",
        "| --- | ---: | ---: |",
        f"| QWK | {kappas[0]} | {kappas[1]} |",
    ]
    for tolerance in DEFAULT_TOLERANCES:
        key = str(tolerance)
        lines.append(
            f"| Consistency (Err ≤ {key}) | {ta['within'][key]:.2%} | {te['within'][key]:.2%} |"
        )
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Local evaluation archive for offline use")
    source.add_argument("--input", type=Path, help="Labeled development JSONL for a full refit")
    parser.add_argument("--features", type=Path, help="Feature cache for a full refit")
    parser.add_argument("--config", type=Path, help="Training configuration for a full refit")
    parser.add_argument("--export", type=Path, help="Export an evaluation ZIP during a full refit")
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        if args.input:
            if not args.features:
                parser.error("--input requires --features")
            from is_core_ordinal.evaluation.refit import refit

            config = args.config or ROOT / "configs/default.yaml"
            _, _, scores = refit(
                args.input, args.features, config, args.export, include_consistency=True
            )
        else:
            if args.features or args.config or args.export:
                parser.error("--features, --config and --export require --input")
            _, _, scores = reproduce(args.archive or release_data(), include_consistency=True)
    print(report(scores))


if __name__ == "__main__":
    main()
