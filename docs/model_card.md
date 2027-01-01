# IS-CORE Ordinal Scoring Framework

## Model details

Version 1.0.0 combines two ordinal kernel ridge models with a pilot estimator for review. Frozen language models supply rubric evidence, contextual representations and information on prior theory. Each ordinal model estimates eight cumulative boundaries and uses leave-one-out calibration.

## Intended use

The software supports research on theory application and theory extension in English-language information systems articles. The article is the unit of analysis. The intended input is a complete, machine-readable research article.

## Training and evaluation

Human consensus ratings provide the supervisory targets. A pilot estimates a priority score for candidate articles. The final model combines the pilot sample and additional articles selected using this criterion. Users can assess agreement against independent human ratings with the evaluation command. Report how the sample was defined and how articles flagged for review were handled.

## Inputs and outputs

Inference requires the original text and either cached features or local copies of Qwen3.5-27B, Qwen3.5-9B and DeBERTa-v3-base MNLI/FEVER/ANLI. Each dimension receives a continuous estimate, a half-point rating and a residual-based distribution. The review field accompanies both ratings.

## Limitations

The procedure depends on the quality of extracted text, explicit theoretical arguments and the authors' characterization of earlier research. Novelty assessments can be affected by omitted citations. Disciplinary terminology and publishing conventions may affect transfer to other research settings. The review criterion combines predicted score deviation with uncertainty. Its interpretation depends on the training distribution.

## Distribution

The numerical scoring and review parameters are released by sitdownkevin under Creative Commons Attribution 4.0 International. Attribute the software version and indicate modifications when redistributing these parameters. Upstream encoders are distributed separately under their own licenses.

[Source code and documentation](https://github.com/sitdownkevin/is-core-ordinal) · [Versioned release](https://github.com/sitdownkevin/is-core-ordinal/releases/tag/v1.0.0)
