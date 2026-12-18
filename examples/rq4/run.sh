#!/usr/bin/env bash
# Fine-tuning experiment (paper §4.7): prepare data, train, evaluate, run and score benchmarks.
# Run from anywhere; paths are relative to examples/rq4. See README.md for the full walkthrough.
#
#   ./run.sh prepare --dataset <hf-dataset-id> [--revision <sha>]
#   ./run.sh train   --config configs/train_gemma4_12b.yaml --prompt-config configs/prompt_gemma4.yaml [overrides]
#   ./run.sh eval    --split splits/main_seed42.json --base <model> [--adapter <dir>] --prompt-config <yaml> --out <jsonl>
#   ./run.sh bench   <base-model> <adapter-dir|none> <results-dir> <prefix> [benchmark ...]
#   ./run.sh score   --results-dir <dir> --prefix <prefix> [--vstar-reference <jsonl>]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

cmd=${1:-}; shift || true
case "$cmd" in
  prepare) exec "$PY" -m pixelproof_sft.data prepare "$@" ;;
  train)   exec "$PY" -m pixelproof_sft.train "$@" ;;
  eval)    exec "$PY" -m pixelproof_sft.evaluate "$@" ;;
  score)   exec "$PY" -m pixelproof_sft.score "$@" ;;
  bench)
    base=$1; adapter=$2; out_dir=$3; prefix=$4; shift 4
    benches=("$@")
    [ ${#benches[@]} -eq 0 ] && benches=(mathvista naturalbench blink docvqa gqa aokvqa cvbench vsr
      blindtest vlmsarebiased puzzlevqa algopuzzlevqa pgm clevr vstar)
    mkdir -p "$out_dir"
    for b in "${benches[@]}"; do
      args=(--base "$base" --batch-size "${BATCH_SIZE:-4}" --out "$out_dir/${prefix}_$b.jsonl")
      [ "$adapter" != none ] && args+=(--adapter "$adapter")
      # Qwen3.8 answers with thinking turned off everywhere except MathVista, as in the paper.
      if [[ "$base" == *Qwen* && "$b" != mathvista ]]; then args+=(--disable-thinking); fi
      echo "== $b"
      "$PY" "pixelproof_sft/benchmarks/${b}_eval.py" "${args[@]}"
    done ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
