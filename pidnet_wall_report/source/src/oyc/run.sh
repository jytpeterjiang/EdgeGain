#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
P=.venv/bin/python
run="${1:-runs}"
mkdir -p "$run"
exec > >(tee -a "$run/progress.log") 2>&1
date
"$P" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print(torch.nn.Conv2d(3,16,3).cuda()(torch.ones(1,3,32,32,device="cuda")).shape)'
"$P" ../boundary_selector.py --self-test
"$P" -u compare.py --split dev --n 10 --out "$run/dev10"
"$P" -u compare.py --split dev --out "$run/dev30"
"$P" -u compare.py --split val100 --out "$run/val100"
"$P" -u train_heads.py --out "$run/heads" --val --workers 8 > "$run/heads.log" 2>&1 &
head_pid=$!
"$P" -u trees.py --out "$run/trees" > "$run/trees.log" 2>&1
"$P" -u trees.py --legacy-align --out "$run/trees_oldalign" > "$run/trees_oldalign.log" 2>&1
wait "$head_pid"
"$P" verify.py "$run"
echo COMPLETE
date
