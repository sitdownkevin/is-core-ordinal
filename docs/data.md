# Data requirements

The readers accept UTF-8 JSON Lines, optionally compressed with gzip (`.jsonl.gz`). Use a unique ASCII alphanumeric identifier for each article. Include the same identifier across features, predictions and annotations. If provided, `sha256` must match the UTF-8 bytes of the prepared text.

## Article input

```json
{"key":"ExampleA","text":"# Article title\n\nFull article text ..."}
```

Use complete Markdown or plain text. Alternatively, supply `title` and `body`. The preparation function removes recognizable boilerplate, links and bibliography sections. The `text` field takes precedence when present. Check the reading order when extracting text from a multicolumn PDF.

## Training records

```json
{"key":"ExampleB","text":"# Another article\n\nFull article text ...","ta":5,"te":3,"inner":2}
```

Both labels are integer category indices from 0 through 8. The corresponding score is `1 + index / 2`. The nonnegative integer `inner` identifies a paper-level development fold. The configured pilot fold determines the initial training set. Keep all versions of a paper within the same partition.

## Evaluation records

```json
{"key":"ExampleA","ta":3.5,"te":2.5}
```

Evaluation labels are **rating points** from 1.0 to 5.0 in increments of 0.5. The example records illustrate field types. Each empirical evaluation requires independently obtained human ratings.

## Data availability

The [selective replication archive](https://github.com/sitdownkevin/is-core-ordinal/releases/tag/selected-v1) contains numerical inputs, fitted scoring parameters and grouped frequencies of human ratings. The three folds use independently shuffled candidate positions. The archive stores lexical features as word presence in the fitted vocabulary. Article identifiers, source texts and individual human annotations remain with the data custodians. Full refitting requires authorized access to the labeled corpus and fold assignments.

The fictional articles in `examples/` support a separate software demonstration. Store local data under the ignored `data/` directory. [Archive layout and protocol](reproducibility.md)
