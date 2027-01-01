# Reproducibility

## Reproduce pooled agreement on selected development articles

Use the [selected-v1 source](https://github.com/sitdownkevin/is-core-ordinal/tree/selected-v1) and run the following commands from the repository root.

```bash
python -m pip install -e .
python scripts/evaluate_selected.py
```

The first invocation downloads the numerical archive to `data/` and checks it against [the reference SHA-256 digest](../configs/replication.sha256). Subsequent invocations reuse the verified archive. CPU execution uses the core package dependencies. For offline replication, place the [archive](https://github.com/sitdownkevin/is-core-ordinal/releases/download/selected-v1/is-core-ordinal-selected-v1.zip) in `data/` under its original name and run the same command.

### Population and estimand

Each of three rounds uses two folds as the pilot sample and the third as the candidate pool. The pilot ranks candidates using distance from the pilot mean and uncertainty at eight rating boundaries. The highest-ranked quarter, rounded up, forms the reserved group. The final estimators train on the pilot sample and the remaining candidates. Training samples overlap across rounds. The reserved groups are disjoint, and each article receives a prediction from a fit that excluded it.

Coverage is the number of reserved articles divided by the total number of candidates across rounds. The script computes one QWK per dimension after pooling the reserved groups. This retrospective estimate is conditional on selection within the development corpus, which also informed model and protocol choices. Generalization to the full population requires an independent evaluation.

### Archive layout and computation

- `protocol.json` records the reservation fraction.
- Each `fold*/pilot.npz` contains the eight pilot estimates per dimension for every candidate and the pilot label means and variances. The script recalculates ranks and checks the selected positions against the numerical inputs.
- Each `fold*/inputs.npz` contains the reserved articles' feature arrays, lexical presence indicators and shuffled candidate positions. Each `fold*/weights/` contains a portable TA and TE checkpoint. The script evaluates these inputs using the same ordinal estimators and calibration as text inference.
- `reference.json` contains groups of anonymous row positions and nine human rating frequencies per group. During export, rows sharing the same discrete prediction are grouped separately for TA and TE. During replication, the model supplies the predicted grade for each group. The script checks that all members receive the same grade, then adds the human frequencies to the corresponding column of the joint count matrix. It evaluates QWK with those counts as sample weights.

Grouping preserves the joint counts for the released experiment. A model that splits a reference group requires individual human labels. The grouped data therefore support verification of these checkpoints on this selection. The export procedure compares the grouped estimates with the original article-level estimates.

## Refit from authorized article data

Prepare labeled articles and the original three-fold assignment according to the [data specification](data.md). Use the original feature cache or run the [encoders](inference.md). The following command refits the pilots and both scoring models in every round.

```bash
python scripts/evaluate_selected.py --input data/training.jsonl --features features/training
```

Append `--export runs/replication.zip` to create a local numerical archive. Export reshuffles candidate positions within each fold, verifies membership and checks that grouped and individual QWK agree to numerical precision. Use `--archive runs/replication.zip` to run a locally generated archive.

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
    data/reference.jsonl runs/replication
```

Use a new run directory for each independent fit. Keep the local training manifest with the analysis record. The training command checks for duplicate article texts and the fitted checkpoint checks for previously seen identifiers and text digests when the local manifest is present.

## Computational environments

The CPU reference implementation was tested with Python 3.13, NumPy 2.4.4, SciPy 1.17.1 and scikit-learn 1.8.0. The full-text extraction example used Python 3.10, PyTorch 2.6.0 and Transformers 5.20.2 on an NVIDIA A800 with 80 GB of memory. The prior-work and entailment stages used Python 3.13, PyTorch 2.12.0 and Transformers 5.9.0. Separate environments can exchange the cache archives.

The [encoder file manifest](../configs/encoder_checksums.json) lists the byte length and SHA-256 digest of each reference model file. Record the exact tokenizer, accelerator, package versions and model files for each replication. Differences in precision, kernels and hardware can affect continuous estimates near rating boundaries.
