# Methodology

## Measurement

The framework operationalizes two dimensions of theoretical contribution. Theory application (TA) measures the extent to which predictions follow from articulated theoretical reasoning. Theory extension (TE) assesses the change in the focal theoretical claim relative to prior work as described in the article. Each dimension has nine ordered categories. An index $y \in \{0,\ldots,8\}$ corresponds to $1+y/2$ rating points.

The criteria draw on Colquitt and Zapata-Phelan (2007), *Trends in Theory Building and Theory Testing: A Five-Decade Study of the Academy of Management Journal*, Academy of Management Journal, 50(6), 1281–1303. [Original article](https://doi.org/10.5465/amj.2007.28165855) The repository defines the operational categories in the [rating rubric](../configs/rubric.json).

## Evidence and representations

The full-text encoder partitions long articles at paragraph boundaries where possible. The prompt and passage together fit within 8,192 tokens. The model pools the rating logits with weights proportional to the character count of each window. A second judgment uses excerpts selected by linguistic cues. Additional probes represent evidence for individual criteria and the stated basis of numbered predictions.

The passage encoder identifies sections concerning prior theory, conceptual gaps, contributions and the reasoning that precedes predictions. It uses normalized final-token representations at layers 31, 47, 55 and 63 for TA. Both tasks use normalized mean-pooled representations at layers 31 and 47. Layer indices start at zero.

For TE, a four-bit language model encodes the paper's account of prior work. A natural language inference model estimates entailment, neutrality and contradiction between prior evidence and focal predictions. When explicit hypotheses are absent, the procedure uses claims from the abstract or contribution passages. Cross-products combine the rubric features with direct evidence, prior-work judgments and entailment logits.

The lexical features encode word presence. TA retains terms appearing in at least 11% of the training documents. TE uses a 55% cutoff and weights each retained term by the square root of its prevalence. The pilot and the final models estimate their vocabularies separately.

## Training sample selection

The pilot fold provides labels for estimating provisional boundary regressions. For each candidate article and dimension, the selection criterion subtracts five times the mean of $p_j(1-p_j)$ from the squared standardized deviation of the summed estimates from the pilot mean. Here $p_j$ is the clipped estimate for boundary $j$. The ranking weights TE by 1 and TA by 0.5.

Training reserves the highest-ranked fraction of candidates and combines the remaining articles with the pilot fold. The final TA and TE models are fitted on this combined sample. The pilot regressions serve only to select training articles.

## Ordinal estimation

For rating boundary $j \in \{0,\ldots,7\}$ the binary target is $z_{ij}=\mathbf{1}(y_i>j)$. Each feature block contributes a centered linear kernel scaled by its mean diagonal. The composite kernel is a weighted sum of these matrices. Each boundary regression minimizes the following objective with a free intercept.

$$
\sum_i w_{ij}\left(z_{ij}-b_j-f_j(x_i)\right)^2
+\lambda\lVert f_j\rVert_{\mathcal H}^2.
$$

TA uses separate log-support contrasts for each boundary. The contrast compares rubric anchors above and below the boundary for full-text, focused and passage judgments. TE increases the contribution of difficult training examples at the four lower boundaries. The weights derive from absolute leave-one-out residuals and have unit mean.

The estimated level is the sum of the eight fitted values clipped individually to the unit interval. The boundary regressions are fitted separately, so the estimates can depart from monotonicity.

## Calibration and decoding

An affine transformation aligns the mean and standard deviation of the leave-one-out predictions with those of the human labels. The calibrated level is clipped to the label range. The discrete score uses nearest-integer rounding of the level, with ties to even, followed by conversion to rating points.

The model adds empirical residual quantiles to the calibrated level and interpolates the resulting values between neighboring categories. Their average yields the reported nine-category distribution. The discrete score derives from the calibrated level.
