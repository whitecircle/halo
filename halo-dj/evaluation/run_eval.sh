#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$HERE"

MODEL="Qwen/Qwen3-4B-Instruct-2507"
ADAPTER=""
DATA="$HERE/data/evaluation/jamendo/eval_test.jsonl"
SEEDS="1 2 3"
TEMP="0.7"
LIMIT=""
OUT="/tmp/dj_eval"
BATCH="16"
# Public HF dataset that holds eval_test.jsonl, used when --data is not on disk (a clean checkout has no data/).
DATA_REPO="${DJ_EVAL_DATA_REPO:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2;;
    --adapter) ADAPTER="$2"; shift 2;;
    --data) DATA="$2"; shift 2;;
    --seeds) SEEDS="$2"; shift 2;;
    --temperature) TEMP="$2"; shift 2;;
    --limit) LIMIT="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --batch_size) BATCH="$2"; shift 2;;
    --data_repo) DATA_REPO="$2"; shift 2;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done

if [[ ! -f "$DATA" ]]; then
  if [[ -z "$DATA_REPO" ]]; then
    echo "missing $DATA: pass --data, or --data_repo <public HF dataset> (or set DJ_EVAL_DATA_REPO)" >&2; exit 2
  fi
  DATA="$(python -c 'import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], repo_type="dataset"))' "$DATA_REPO" "$(basename "$DATA")")"
  echo "eval data: $DATA_REPO -> $DATA"
fi

TAG="$(basename "${ADAPTER:-$MODEL}")_$(basename "$DATA" .jsonl)_t${TEMP}"
mkdir -p "$OUT/$TAG"
PREDS=()
for S in $SEEDS; do
  P="$OUT/$TAG/preds_seed${S}.jsonl"
  python -m evaluation.generate_dj --model "$MODEL" ${ADAPTER:+--adapter "$ADAPTER"} --data "$DATA" \
    --out "$P" --seed "$S" --temperature "$TEMP" --batch_size "$BATCH" ${LIMIT:+--limit "$LIMIT"}
  PREDS+=("$P")
done

if [[ -n "$LIMIT" ]]; then  # eval.py asserts one output per row, so score the same first N rows
  head -n "$LIMIT" "$DATA" > "$OUT/$TAG/data_limit.jsonl"; DATA="$OUT/$TAG/data_limit.jsonl"
fi
python -m evaluation.score_seeds --data "$DATA" --out "$OUT/$TAG/result.json" "${PREDS[@]}"
echo "result: $OUT/$TAG/result.json"
