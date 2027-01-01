"""Reproduce pooled agreement for three disjoint, selected development subsets."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from threadpoolctl import threadpool_limits

from is_core_ordinal.artifacts import checksum
from is_core_ordinal.evaluation.replication import reproduce

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "is-core-ordinal-selected-v1.zip"
RELEASE = "https://github.com/sitdownkevin/is-core-ordinal/releases/download/selected-v1"


def release_data():
    target = ROOT / "data" / ARCHIVE
    expected = (ROOT / "configs/replication.sha256").read_text(encoding="ascii").split()[0]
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
            raise ValueError("Replication archive checksum mismatch")
        path.replace(target)
    return target


def report(selected, eligible, scores):
    values = {d: "undefined" if k is None else f"{k:.4f}" for d, k in scores.items()}
    return f"""# Pooled agreement on three disjoint development subsets

| Selected / eligible | Coverage | TA QWK | TE QWK |
| ---: | ---: | ---: | ---: |
| {selected} / {eligible} | {selected / eligible:.2%} | {values["ta"]} | {values["te"]} |

Each pilot selected articles by predicted distance from the mean and rating uncertainty."""


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Local replication archive for offline use")
    source.add_argument("--input", type=Path, help="Labeled development JSONL for a full refit")
    parser.add_argument("--features", type=Path, help="Feature cache for a full refit")
    parser.add_argument("--config", type=Path, help="Training configuration for a full refit")
    parser.add_argument("--export", type=Path, help="Export a replication ZIP during a full refit")
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        if args.input:
            if not args.features:
                parser.error("--input requires --features")
            from is_core_ordinal.evaluation.refit import refit

            config = args.config or ROOT / "configs/default.yaml"
            result = refit(args.input, args.features, config, args.export)
        else:
            if args.features or args.config or args.export:
                parser.error("--features, --config and --export require --input")
            result = reproduce(args.archive or release_data())
    print(report(*result))


if __name__ == "__main__":
    main()
