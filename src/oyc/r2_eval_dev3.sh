#!/usr/bin/env bash
set -euo pipefail
source /root/autodl-tmp/pidnet_wall/env.sh
cd "$REPO_DIR"
PY=/root/autodl-tmp/pidnet_wall/venv/bin/python
OUT="$WORK/runs/r2_dev3_eval"
if [ -e "$OUT" ]; then echo "OUT_EXISTS $OUT"; exit 3; fi
args=(--split edge_dev3 --out "$OUT" --head official)
for g in B0 U2 CB TW; do
  for s in 42 43 44; do
    f="$WORK/runs/r2_${g}_s${s}/final_head.pt"
    test -f "$f" || { echo "MISSING $f"; exit 4; }
    args+=(--head "${g}_s${s}=${f}")
  done
done
echo "EVAL_START $(date '+%F %T %Z')"
"$PY" src/oyc/eval_models.py "${args[@]}"
echo "EVAL_DONE $(date '+%F %T %Z')"
