# IS-CORE Ordinal Scoring Framework

**Automated Assessment of Theoretical Contribution Using Large Language Model Representations and Ordinal Regression**

IS-CORE estimates two dimensions of theoretical contribution in information systems research articles. Each article receives a rating for theory application (TA) and theory extension (TE) on a scale from 1.0 to 5.0 in half-point increments.

[Model weights](https://github.com/sitdownkevin/is-core-ordinal/releases/tag/v1.0.0) · [Methodology](docs/methodology.md) · [Model card](docs/model_card.md) · [Reproducibility](docs/reproducibility.md)

## Theoretical background

**Theory application** concerns how authors justify their predictions. The rubric distinguishes speculation, references to empirical findings, conceptual arguments, established models, and explicit derivation from theory.

**Theory extension** concerns how the focal claim develops prior theory. The rubric distinguishes replication, an initial empirical test of a proposed effect, a new contingency or mechanism, a previously unexamined relationship, and a new or substantially revised construct.

The rating criteria adapt the theoretical contribution framework of Colquitt and Zapata-Phelan (2007). The machine-readable rubric specifies the intermediate categories. [Rating criteria](configs/rubric.json)

## Methodology

![IS-CORE feature extraction, ordinal regression and review assessment](assets/architecture.png)

Frozen language models extract representations of the article, rubric judgments and evidence concerning earlier research. Two ordinal kernel ridge models learn from human ratings. Each model estimates support for exceeding eight thresholds, then calibrates the sum of these estimates. A pilot estimator independently recommends articles for human review. [Mathematical formulation](docs/methodology.md) · [Vector figure](assets/architecture.pdf)

## Installation

Use Python 3.10 or later. The example below runs on CPU with the supplied representations of two fictional articles.

```bash
git clone https://github.com/sitdownkevin/is-core-ordinal.git
cd is-core-ordinal
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Pretrained models and quick start

Download the ordinal models and review estimator. The download script verifies the release archive and each parameter file.

```bash
python scripts/download_weights.py --version v1.0.0
python examples/quickstart.py
```

To save the same illustrative predictions as JSON Lines, run the following command.

```bash
is-core-ordinal predict --input examples/sample_papers.jsonl \
    --features examples/sample_features --weights checkpoints \
    --output predictions.jsonl
```

## Data preparation

Use UTF-8 JSON Lines with one complete article per record. Each input requires a unique alphanumeric `key` and the article `text`. Training uses integer category indices. Evaluation uses reference scores in rating points. [Data formats](docs/data.md)

## Feature extraction

For new articles, install the extraction dependencies on a CUDA host and configure the three local model directories in `configs/backbones.yaml`. The encoders can run on separate hosts. [Backbone setup and extraction](docs/inference.md)

```bash
python -m pip install -e ".[extraction]"
is-core-ordinal extract --input data/unseen.jsonl --output features/unseen
```

## Training

Use development articles with human ratings and a paper-level partition. Training estimates the ordinal models, calibration parameters and review rule. [Training protocol](docs/training.md)

```bash
is-core-ordinal extract --input data/training.jsonl --output features/training
is-core-ordinal train --input data/training.jsonl --features features/training \
    --config configs/default.yaml --output runs/weights
```

## Inference

```bash
is-core-ordinal predict --input data/unseen.jsonl --features features/unseen \
    --weights checkpoints --output predictions.jsonl
```

Select `--weights runs/weights` to use a locally fitted checkpoint. Each output contains continuous estimates, discrete ratings, estimated rating distributions and a review recommendation. [Python and command-line interfaces](docs/inference.md)

## Evaluation

```bash
is-core-ordinal evaluate --predictions predictions.jsonl \
    --reference data/reference.jsonl --output evaluation
```

The evaluation command pairs predictions and human ratings by article identifier. It produces agreement statistics, uncertainty intervals and confusion matrices for both dimensions. [Metric definitions](docs/evaluation.md)

## Reproducibility

The repository contains the scoring implementation, model specifications, fictional examples and automated tests. Researchers supply their own article texts, human annotations and evaluation partitions. [Reproduction procedure](docs/reproducibility.md)

## Intended use and limitations

The framework supports research on theoretical contributions in English-language articles. Estimates of novelty depend on the article's account of prior work. Researchers should examine agreement with human coders in their target population and document how they use review recommendations. [Model card](docs/model_card.md)

## Citation

sitdownkevin. *IS-CORE: Automated Assessment of Theoretical Contribution Using Large Language Model Representations and Ordinal Regression* (version 1.0.0) [Computer software]. GitHub. [Citation metadata](CITATION.cff)

## License

The source code is available under the [MIT License](LICENSE). The released ordinal and review parameters are licensed under [CC BY 4.0](configs/CC-BY-4.0.txt). The upstream language models retain their respective licenses.
