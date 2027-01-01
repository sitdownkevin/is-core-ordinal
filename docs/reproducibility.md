# Reproducibility

## Evaluate agreement with human ratings

Use the [evaluation code](https://github.com/sitdownkevin/is-core-ordinal/tree/evaluation-v1.1) and run the following commands from the repository root.

```bash
python -m pip install -e .
python scripts/evaluate.py
```

The first invocation downloads the numerical archive to `data/` and checks it against [the reference SHA-256 digest](../configs/evaluation.sha256). Subsequent invocations reuse the verified archive. CPU execution uses the core package dependencies. For offline evaluation, place the [archive](https://github.com/sitdownkevin/is-core-ordinal/releases/download/evaluation-v1/is-core-ordinal-evaluation-v1.zip) in `data/` under its original name and run the same command.

### Evaluation procedure

In each round, the pilot models use two development folds to rank articles in the third by predicted distance from the pilot mean and uncertainty at eight rating boundaries. The highest-ranked quarter, rounded up, forms the evaluation group. The final models train on the other articles. Each article contributes at most one prediction to the pooled calculation of quadratic weighted kappa.

### Archive layout and computation

- `protocol.json` records the reservation fraction.
- Each `fold*/pilot.npz` contains the eight pilot estimates per dimension for every candidate and the pilot label means and variances. The script recalculates ranks and checks the resulting positions against the numerical inputs.
- Each `fold*/inputs.npz` contains the reserved articles' feature arrays, lexical presence indicators and shuffled candidate positions. Each `fold*/weights/` contains a portable TA and TE checkpoint. The script evaluates these inputs using the same ordinal estimators and calibration as text inference.
- `reference.json` contains groups of anonymous row positions and nine human rating frequencies per group. During export, rows sharing the same discrete prediction are grouped separately for TA and TE. During evaluation, the model supplies the predicted grade for each group. The script checks that all members receive the same grade, then adds the human frequencies to the corresponding column of the joint count matrix. It evaluates QWK with those counts as sample weights.

For each tolerance (0.5, 1.0, 1.5, 2.0, 2.5 and 3.0 points), the script sums the joint counts where the absolute difference between the human and model ratings is at most the tolerance. It divides by the total count and displays the result as a percentage. A model that splits a reference group requires individual human labels.

## Refit from authorized article data

Prepare labeled articles and the original three-fold assignment according to the [data specification](data.md). Use the original feature cache or run the [encoders](inference.md). The following command refits the pilots and both scoring models in every round.

```bash
python scripts/evaluate.py --input data/training.jsonl --features features/training
```

Append `--export runs/evaluation.zip` to create a local numerical archive. Export reshuffles candidate positions within each fold, verifies membership and compares both QWK and the six consistency rates with the article-level results. Use `--archive runs/evaluation.zip` to run a locally generated archive.

## Reproduce the software demonstration

From a clean checkout, install the package and run the tests.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/download_weights.py --version v2.0.0
python examples/quickstart.py
```

The examples use fictional texts and cached model representations. They demonstrate the mechanics of inference. The test suite uses artificial targets for estimation and evaluation.

## Replicate the method on an independent corpus

Prepare labeled development articles, unlabeled evaluation articles and a separate reference file according to the [data specification](data.md). Record document provenance, rating procedures, partition assignments and the intended evaluation population. Install the encoders according to the [inference guide](inference.md).

```bash
bash scripts/reproduce.sh data/training.jsonl data/unseen.jsonl \
    data/reference.jsonl runs/evaluation
```

Use a new run directory for each independent fit. Keep the local training manifest with the analysis record. The training command checks for duplicate article texts and the fitted checkpoint checks for previously seen identifiers and text digests when the local manifest is present.

## Computational environments

The CPU reference implementation was tested with Python 3.13, NumPy 2.4.4, SciPy 1.17.1 and scikit-learn 1.8.0. The full-text extraction example used Python 3.10, PyTorch 2.6.0 and Transformers 5.20.2 on an NVIDIA A800 with 80 GB of memory. The prior-work and entailment stages used Python 3.13, PyTorch 2.12.0 and Transformers 5.9.0. Separate environments can exchange the cache archives.

The [encoder file manifest](../configs/encoder_checksums.json) lists the byte length and SHA-256 digest of each reference model file. Record the exact tokenizer, accelerator, package versions and model files for each run. Differences in precision, kernels and hardware can affect continuous estimates near rating boundaries.
