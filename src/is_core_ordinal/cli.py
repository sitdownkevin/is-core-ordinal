"""Command-line interface for representation extraction, estimation, and evaluation."""

from argparse import ArgumentParser
from pathlib import Path

from .data.dataset import document, papers, read_records
from .features.extraction import SHAPES, extract, load_features


def parser():
    root = ArgumentParser(prog="is-core-ordinal", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in [
        ("extract", "Cache contextual and linguistic features"),
        ("train", "Fit the theory application and theory extension models"),
        ("predict", "Score unlabeled articles"),
        ("evaluate", "Measure agreement with reference ratings"),
    ]:
        command = commands.add_parser(name, help=description)
        command.add_argument("--output", type=Path, required=True)
        if name != "evaluate":
            command.add_argument("--input", type=Path, required=True)
        if name == "extract":
            command.add_argument("--stage", nargs="+", choices=list(SHAPES))
        if name in ("extract", "predict"):
            command.add_argument("--config", type=Path, default=Path("configs/backbones.yaml"))
        if name in ("train", "predict"):
            command.add_argument(
                "--features", type=Path, help="Directory containing cached features"
            )
        if name == "train":
            command.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
            command.add_argument("--backbones", type=Path, default=Path("configs/backbones.yaml"))
        if name == "predict":
            command.add_argument("--weights", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--predictions", type=Path, required=True)
            command.add_argument("--reference", type=Path, required=True)
            command.add_argument(
                "--tolerances", type=float, nargs="+", default=[0.5, 1, 1.5, 2, 2.5, 3]
            )
            command.add_argument("--samples", type=int, default=5000)
            command.add_argument("--seed", type=int, default=0)
    return root


def main():
    args = parser().parse_args()
    if args.command == "extract":
        rows = [document(row) for row in read_records(args.input)]
        extract(rows, args.output, args.config, args.stage)
    elif args.command == "train":
        from .training.trainer import train

        rows = papers(args.input, training=True)
        cache = args.features
        if cache is None:
            cache = args.output.with_name(args.output.name + ".features")
            extract(rows, cache, args.backbones)
        train(rows, load_features(rows, cache), args.config, args.output)
    elif args.command == "predict":
        from .inference.pipeline import predict

        predict(args.input, args.weights, args.config, args.features, args.output)
    else:
        from .evaluation.report import evaluate

        evaluate(
            args.reference,
            args.predictions,
            args.output,
            tolerances=args.tolerances,
            samples=args.samples,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
