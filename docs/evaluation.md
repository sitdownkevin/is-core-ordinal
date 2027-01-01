# Evaluation protocol

Pair the human reference ratings with the discrete model ratings by article identifier. Use rating points in both files. Each identifier must occur exactly once on each side. If supplied, the reference text digest must match the prediction. The evaluation includes all supplied articles, including those flagged for review.

```bash
is-core-ordinal evaluate --predictions predictions.jsonl \
    --reference data/reference.jsonl --output evaluation \
    --tolerances 0.5 1 1.5 2 2.5 3 --samples 5000 --seed 0
```

## Agreement

For the nine categories, let $O_{ij}$ denote observed joint proportions and $E_{ij}$ the product of marginal proportions. Quadratic weighted Cohen's kappa is

$$
\kappa_w = 1-\frac{\sum_{ij}(i-j)^2 O_{ij}}{\sum_{ij}(i-j)^2 E_{ij}}.
$$

The linear variant uses absolute distance. Unweighted kappa assigns unit weight to every disagreement. A zero expected disagreement yields an undefined estimate, represented as `null` in JSON.

For model rating $m_i$, human rating $h_i$ and tolerance $t$, agreement within tolerance is the proportion satisfying $|m_i-h_i|\leq t$. Exact agreement uses $t=0$. Mean absolute error and signed bias use rating points. Positive bias indicates higher model scores.

## Uncertainty

The percentile interval for quadratic weighted kappa resamples paired articles with replacement. The procedure omits resamples with zero expected disagreement. The interval is undefined if every resample is degenerate. It describes sampling variability conditional on the fitted model.

## Outputs

The output directory contains `metrics.json`, `agreement.csv`, `report.md` and one confusion matrix per dimension in PDF and PNG. Rows denote human ratings and columns denote model ratings. Counts retain all nine categories, including categories with zero observations. The CSV and Markdown reports express agreement as a proportion.
