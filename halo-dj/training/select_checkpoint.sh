#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
RUN="$1"
BASE="${2:-Qwen/Qwen3-4B-Instruct-2507}"
OUT="/tmp/dj_select/$(basename "$RUN")"
mkdir -p "$OUT"

shopt -s nullglob
CHECKPOINTS=("$RUN"/checkpoint-*)
if [[ ${#CHECKPOINTS[@]} -eq 0 ]]; then echo "No checkpoints in $RUN" >&2; exit 1; fi
for CK in "${CHECKPOINTS[@]}"; do
  bash "$HERE/evaluation/run_eval.sh" --model "$BASE" --adapter "$CK" --data "$HERE/data/evaluation/jamendo/eval_val.jsonl" \
    --seeds 1 --temperature 0 --out "$OUT" > "$OUT/$(basename "$CK").log" 2>&1 || echo "failed: $CK (see log)"
done

python - "$OUT" <<'EOF'
import glob, json, os, sys
rows = []
for p in glob.glob(os.path.join(sys.argv[1], "*", "result.json")):
    a = json.load(open(p))["aggregate"]
    c, r = a["constraints"], a["relevance"]
    score = (c["constraints_ok"]["mean"] + r["mood_precision"]["mean"] + r["gold_overlap"]["mean"]) / 3
    rows.append((score, os.path.basename(os.path.dirname(p)), c["constraints_ok"]["mean"],
                 r["mood_precision"]["mean"], r["gold_overlap"]["mean"]))
rows.sort(key=lambda x: -x[0])
print(f"{'checkpoint':<45} {'select':>7} {'constr':>7} {'mood':>7} {'gold':>7}")
for s, n, c, m, g in rows:
    print(f"{n:<45} {s:7.1f} {c:7.1f} {m:7.1f} {g:7.1f}")
if rows:
    print(f"\nbest on eval_val: {rows[0][1]}")
EOF
