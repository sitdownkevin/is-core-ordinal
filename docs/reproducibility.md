# Reproducibility

## Reproduce the software demonstration

From a clean checkout, install the package and run the tests.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/download_weights.py --version v1.0.0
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
