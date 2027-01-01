# Training the ordinal estimators

## Inputs and configuration

Assign articles to a development corpus and a separate evaluation corpus at the article level. Give each development record an `inner` fold, as specified in [Data requirements](data.md). Keep the evaluation labels separate from the inference input.

The [default configuration](../configs/default.yaml) specifies the pilot fold, reservation fraction, minimum word frequency in documents and regularization coefficients. Both pilot label vectors must have positive variance. For small illustrative datasets, the minimum document frequency must fit the number of pilot articles.

## Estimation procedure

1. Estimate the pilot models from the designated fold.
2. Rank the remaining articles using the pilot predictions. Reserve the upper fraction of the pool according to the [sampling criterion](methodology.md#training-sample-selection).
3. Fit the final scoring models on the pilot and the remaining candidates. Refit the vocabulary, feature transformations and calibration parameters in this sample.
4. Save the two ordinal estimators, their calibration parameters and the shared vocabulary.

This procedure simulates selective acquisition of labels within a labeled development corpus. A tie across the cutoff requires a fraction with a distinct boundary. Evaluation on an independently defined corpus permits assessment on the intended article population.

## Commands

```bash
is-core-ordinal extract --input data/training.jsonl --output features/training
is-core-ordinal train --input data/training.jsonl \
    --features features/training --config configs/default.yaml \
    --output runs/weights
```

Omitting `--features` runs extraction first. The `--backbones` option selects its configuration. Choose an empty output directory. The checkpoint contains numerical parameters, an ordered vocabulary and model metadata. A local training manifest records article identifiers and text digests for overlap detection. The export utility packages only the files required for distribution.

```bash
python scripts/export_weights.py --weights runs/weights --output dist
```

The export script includes this project's model card and weight license. Check these descriptions and terms before distributing a model trained on a different corpus.
