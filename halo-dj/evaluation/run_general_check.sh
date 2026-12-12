#!/usr/bin/env bash
# General-capability check (IFEval, MMLU, GSM8K, BFCL tool use): base model vs trained DJ model.
# Usage:
#   bash evaluation/run_general_check.sh --only base                       # base only, cached for later
#   bash evaluation/run_general_check.sh --adapter <grpo-adapter-dir>      # base vs trained
#   bash evaluation/run_general_check.sh --model <merged-sft> --adapter <grpo-adapter-dir>
#   bash evaluation/run_general_check.sh --model <fully-merged-checkpoint>
#   add --limit 10 for a smoke test
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

BASE="Qwen/Qwen3-4B-Instruct-2507"
MODEL=""
ADAPTERS=()
NAME="trained"
ONLY="both"
OUT="/tmp/dj_general"
LIMIT="0"
BATCH="32"
TASKS="ifeval,mmlu,gsm8k,bfcl"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --adapter) ADAPTERS+=(--trained_adapter "$2"); shift 2;;
    --name) NAME="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --limit) LIMIT="$2"; shift 2;;
    --batch_size) BATCH="$2"; shift 2;;
    --tasks) TASKS="$2"; shift 2;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done

python -m evaluation.general_check --base_model "$BASE" ${MODEL:+--trained_model "$MODEL"} ${ADAPTERS[@]+"${ADAPTERS[@]}"} \
  --trained_name "$NAME" --only "$ONLY" --out "$OUT" --limit "$LIMIT" --batch_size "$BATCH" --tasks "$TASKS"
