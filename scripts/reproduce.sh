#!/usr/bin/env bash
# Run from the repository root with a new output directory.
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo "Usage: $0 training.jsonl unseen.jsonl reference.jsonl run-directory" >&2
  exit 2
fi
run="$4"
mkdir -p "$run"
is-core-ordinal extract --input "$1" --output "$run/train_features"
is-core-ordinal train --input "$1" --features "$run/train_features" --output "$run/weights"
is-core-ordinal extract --input "$2" --output "$run/test_features"
is-core-ordinal predict --input "$2" --features "$run/test_features" \
    --weights "$run/weights" --output "$run/predictions.jsonl"
is-core-ordinal evaluate --reference "$3" --predictions "$run/predictions.jsonl" \
    --output "$run/evaluation"
