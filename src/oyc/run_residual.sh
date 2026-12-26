#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4
run=${1:-runs/res42}
edge=${2:-runs/heads/native_2_ep4.pt}
mkdir -p "$(dirname "$run")"
mkdir "$run"
experiment() {
    .venv/bin/python -u edge_residual.py "$@" --edge "$edge"
}
experiment smoke
experiment train --n 2 --epochs 1 --out "$run/test_train"
experiment eval --ckpt "$run/test_train/epoch1.pt" --split edge_dev --n 2 --out "$run/test_eval"
experiment train --n 100 --epochs 4 --batch 2 --seed 42 --out "$run/train100"
experiment eval --ckpt "$run/train100/epoch4.pt" --split edge_dev --n 30 --out "$run/dev30"
.venv/bin/python -c 'import csv,sys; rows=list(csv.DictReader(open(sys.argv[1],encoding="utf-8-sig"))); assert len(rows)==6 and all(int(r["changed_valid"]) for r in rows[2:])' "$run/dev30/summary.csv"
experiment eval --ckpt "$run/train100/epoch4.pt" --split val100 --out "$run/val100"
echo DONE
