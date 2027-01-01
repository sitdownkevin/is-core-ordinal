# Inference

## Encoders

The checkpoint operates on article representations and cleaned text. The example cache contains representations of the two fictional articles supplied in this repository. To encode new articles, install a CUDA-compatible PyTorch distribution on Linux and the optional extraction dependencies. The full-text model uses bfloat16. The prior-work model uses a custom four-bit linear projection with token embeddings on the CPU. The entailment model uses float32 on the CPU.

Obtain the corresponding model snapshots, including their tokenizers, in local directories. The following commands use the Hugging Face CLI.

```bash
python -m pip install -e ".[extraction]"
hf download Qwen/Qwen3.5-27B --local-dir backbones/Qwen3.5-27B
hf download Qwen/Qwen3.5-9B --local-dir backbones/Qwen3.5-9B
hf download MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
    --revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb \
    --local-dir backbones/DeBERTa-v3-base-mnli-fever-anli
```

The paths in [backbones.yaml](../configs/backbones.yaml) resolve relative to the configuration file. To assign the encoders to separate hosts, specify the corresponding `--stage` and combine the resulting files in one directory.

```bash
is-core-ordinal extract --input data/unseen.jsonl --stage rubric --output features/unseen
is-core-ordinal extract --input data/unseen.jsonl --stage prior nli --output features/unseen
```

Each stage writes one numeric archive per article. The loader checks the document key, text digest, feature schema and dimensions. Use a fresh cache when changing encoder revisions, prompts or numerical precision.

## Python interface

```python
from pathlib import Path
from is_core_ordinal import TheoryScorer

model = TheoryScorer.from_pretrained("checkpoints", config="configs/backbones.yaml")
article = Path("data/article.txt").read_text(encoding="utf-8")
result = model.predict(key="PaperA", text=article)
print(result["ta"]["score"], result["te"]["score"])
```

Supply `features="features/unseen"` to `predict` or `predict_batch` to reuse a cache. The original text provides the lexical features. Each input must match its cached digest. The command-line equivalent is `is-core-ordinal predict --input data/unseen.jsonl --weights checkpoints --features features/unseen --output predictions.jsonl`. Omit `--features` to extract representations in a temporary directory.

## Output fields

| Field | Interpretation |
|---|---|
| `key`, `sha256` | Document identity and text digest |
| `ta.score`, `te.score` | Discrete half-point ratings |
| `ta.continuous`, `te.continuous` | Calibrated continuous estimates |
| `ta.probs`, `te.probs` | Nine residual-based probabilities in ascending category order |

Version 2 accepts both the original and current checkpoints. Each record contains only the four top-level fields `key`, `sha256`, `ta` and `te`.

The distributed parameters are independent of local article identifiers. Researchers using them for evaluation must establish sample independence from training through their own provenance records.
