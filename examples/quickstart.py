"""Run the released scoring models on two fictional articles using cached features."""

from argparse import ArgumentParser
from pathlib import Path

from is_core_ordinal import TheoryScorer
from is_core_ordinal.data.dataset import papers


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    example = Path(__file__).resolve().parent
    scorer = TheoryScorer.from_pretrained(args.weights)
    results = scorer.predict_batch(
        papers(example / "sample_papers.jsonl"), features=example / "sample_features"
    )
    for row in results:
        print(
            f"{row['key']}  TA {row['ta']['score']:.1f}  TE {row['te']['score']:.1f}  Review {row['review']}"
        )


if __name__ == "__main__":
    main()
