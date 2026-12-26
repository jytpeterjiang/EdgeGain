#!/usr/bin/env bash
# Re-run the complete PIDNet-S wall experiment into a NEW, non-overwriting directory.
# Usage on the AutoDL host:
#   bash reproduce.sh --check
#   bash reproduce.sh --out /root/autodl-tmp/pidnet_wall/reproduced_YYYYMMDD_HHMMSS
# The default (no arguments) is the read-only --check entry point.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-/root/autodl-tmp/pidnet_wall}"
REPO="${REPO_DIR:-$WORK/repo}"
PY="${PYTHON:-$WORK/venv/bin/python}"
export PYTHONPATH="$REPO/src:$REPO/src/oyc${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export CITYSCAPES="${CITYSCAPES:-$WORK/data}"
export WEIGHTS="${WEIGHTS:-$WORK/weights}"

usage() {
  cat <<'EOF'
Usage:
  bash reproduce.sh                # same as --check (read-only)
  bash reproduce.sh --check        # verify MANIFEST + print the locked result
  bash reproduce.sh --out NEWDIR   # train/evaluate the Round-1 pipeline into a new directory

--out refuses to overwrite an existing path. Prerequisites: the server work tree at
$WORK/repo on branch oyc-wall-reproduction (the Round-1 scripts are also archived
under source/src/oyc), the
Cityscapes train/val data, the official checkpoint at $WORK/weights/PIDNet_S_Cityscapes_val.pt,
and the provided archived head in weights/provided_oyc_native_2_ep4.pt.
The bundled source/ directory is an ARCHIVE for inspection; common.py resolves data
and reference code relative to its own location, so use $WORK/repo for execution.
--out reproduces the Round-1 selection/final-val pipeline only. Round2 is archived
under round2/ and is covered by --check; see 第二轮_加权蒸馏实验报告.md for its
12-run protocol and source scripts. Do not mix the two protocols.
EOF
}

check_report() {
  if [[ ! -x "$PY" ]]; then
    echo "ERROR: Python interpreter not found/executable: $PY" >&2
    echo "Run on the AutoDL host with WORK set, or set PYTHON=/path/to/python." >&2
    exit 1
  fi
  cd "$HERE"
  if [[ ! -f MANIFEST.sha256 ]]; then
    echo "ERROR: MANIFEST.sha256 is missing (generated after the final files are in place)." >&2
    exit 1
  fi
  # The checksum manifest covers every file in this directory except itself.
  sha256sum --check --quiet MANIFEST.sha256
  "$PY" - "$HERE" <<'PY'
import csv
import json
import sys
from pathlib import Path

r = Path(sys.argv[1])
required = [
    "实验报告.md", "summary.csv", "per_class.csv", "per_image.csv",
    "group_summary.csv", "five_per_image.csv", "final_confusion.csv",
    "baseline_confusion.csv", "selection.json", "val_groups.json",
    "dev_groups.json", "five_ids.json", "final_metrics.json", "dev_summary.csv",
    "补充核验_旧权重与五图名单.md", "legacy_edge_primary_val/summary.csv",
    "legacy_edge_primary_val/legacy_five_verification.json",
    "第二轮_加权蒸馏实验报告.md", "round2/protocol.json", "round2/splits_r2.json",
    "round2/selection_dev3.json", "round2/dev3/summary.csv", "round2/val/summary.csv",
    "round2/figures/round2_dev3_selection.png", "round2/figures/round2_val_metrics.png",
    "figures/final_metrics.png", "figures/group_inner_error_rate.png",
    "figures/five_01_lindau_000047_000019.png",
    "configs/B_beta2_w2/config.json", "weights/native_2_ep4.pt",
    "weights/B_beta2_w2.pt", "reproduce.sh", "README.md", "environment.txt",
]
missing = [x for x in required if not (r / x).is_file()]
if missing:
    raise SystemExit("MISSING: " + ", ".join(missing))
rows = list(csv.DictReader((r / "summary.csv").open(encoding="utf-8-sig")))
sel = json.loads((r / "selection.json").read_text(encoding="utf-8"))
assert sel["selected"] == "native_2", sel["selected"]
assert len(sel["qualified_candidates"]) == 0
assert sel["exploratory"] == "B_beta2_w2"
assert [x["model"] for x in rows][:3] == ["official", "native_0", "native_2"]
assert len(rows) == 5
sup = json.loads((r / "legacy_edge_primary_val/legacy_five_verification.json").read_text(encoding="utf-8"))
assert sup["same_image_set"] is True
assert sup["legacy_top5_sum_net_new_wrong"] == 167138
r2sel = json.loads((r / "round2/selection_dev3.json").read_text(encoding="utf-8"))
assert r2sel["selected"] == "U2"
assert len(r2sel["qualified"]) == 3
r2val = {x["model"]: x for x in csv.DictReader((r / "round2/val/summary.csv").open(encoding="utf-8-sig"))}
assert len(r2val) == 13
print("CHECK_OK files=MANIFEST entries=%d" % sum(1 for _ in open(r / "MANIFEST.sha256")))
print("SELECTION: selected=%s exploratory=%s qualified=%s" % (
    sel["selected"], sel["exploratory"], sel["qualified_candidates"]))
print("LEGACY_FIVE_CHECK: same_image_set=%s legacy_top5_net=%s" % (
    sup["same_image_set"], sup["legacy_top5_sum_net_new_wrong"]))
print("ROUND2_SELECTION: selected=%s qualified=%s" % (r2sel["selected"], ",".join(r2sel["qualified"])))
print("ROUND2_VAL: B0_s42 inner=%.4f%% U2_s42 inner=%.4f%%" % (
    100 * float(r2val["B0_s42"]["inner_error_rate"]),
    100 * float(r2val["U2_s42"]["inner_error_rate"])))
print("FINAL VAL SUMMARY (percent):")
for x in rows:
    print("  %-18s mIoU=%8.4f boundary=%7.4f thin-boundary=%7.4f "
          "inner_error=%7.3f%% wall_iou=%7.4f" % (
              x["model"], 100 * float(x["mIoU"]), 100 * float(x["boundary_mIoU"]),
              100 * float(x["thin_boundary_mIoU"]), 100 * float(x["inner_error_rate"]),
              100 * float(x["wall_iou"])))
print("CHECK_ONLY: no training, evaluation, or file writes were performed.")
PY
}

if [[ $# -eq 0 ]]; then
  check_report
  exit 0
fi
if [[ $# -eq 1 && "$1" == "--check" ]]; then
  check_report
  exit 0
fi
if [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
  usage
  exit 0
fi
if [[ $# -ne 2 || "$1" != "--out" ]]; then
  usage >&2
  exit 2
fi
OUT="$2"
if [[ ! -x "$PY" ]]; then
  echo "ERROR: Python interpreter not found: $PY" >&2
  exit 1
fi
if [[ -e "$OUT" ]]; then
  echo "ERROR: output path already exists; refusing to overwrite: $OUT" >&2
  exit 1
fi
OUT="$("$PY" - "$OUT" <<'PY'
import sys
from pathlib import Path
print(Path(sys.argv[1]).expanduser().resolve())
PY
)"
for required in \
  "$REPO/src/oyc/train_heads.py" \
  "$REPO/src/oyc/train_generalization.py" \
  "$REPO/src/oyc/eval_models.py" \
  "$REPO/src/oyc/select_model.py" \
  "$REPO/src/oyc/diagnose_wall.py" \
  "$REPO/src/oyc/lock_dev_protocol.py" \
  "$REPO/src/oyc/build_report_data.py" \
  "$REPO/src/oyc/render_figures.py" \
  "$WEIGHTS/PIDNet_S_Cityscapes_val.pt" \
  "$HERE/weights/provided_oyc_native_2_ep4.pt" \
  "$CITYSCAPES/gtFine/val"; do
  [[ -e "$required" ]] || { echo "ERROR: prerequisite missing: $required" >&2; exit 1; }
done

mkdir -p "$OUT/logs" "$OUT/runs" "$OUT/groups"
exec > >(tee "$OUT/reproduce.log") 2>&1
echo "REPRODUCE_START $(date -Is) OUT=$OUT"
cd "$REPO"

# The three pure-Python self-tests; the heavy training path is also self-tested.
"$PY" src/oyc/train_generalization.py --self-test
"$PY" src/oyc/select_model.py --self-test
"$PY" src/oyc/diagnose_wall.py --self-test

# Locked, deterministic group definitions (computed on the original image pairs,
# not from any prediction). See lock_dev_protocol.py for the quantile definitions.
"$PY" src/oyc/lock_dev_protocol.py --split edge_dev \
  --out "$OUT/groups/dev_groups.json" --csv "$OUT/groups/dev_groups.csv"
"$PY" src/oyc/lock_dev_protocol.py --split val \
  --out "$OUT/groups/val_groups.json" --csv "$OUT/groups/val_groups.csv"

# Original baseline trainer: one 4-epoch run creates BOTH heads (w=0 and w=2)
# and evaluates them on edge_dev and val. --val is part of the baseline protocol.
"$PY" src/oyc/train_heads.py --workers 4 --val --out "$OUT/runs/base_42"
"$PY" src/oyc/eval_models.py --split val --threads 4 \
  --out "$OUT/runs/baseline_val_eval" \
  --head official \
  --head "native_0=$OUT/runs/base_42/native_0_ep4.pt" \
  --head "native_2=$OUT/runs/base_42/native_2_ep4.pt" \
  --head "provided_native_2=$HERE/weights/provided_oyc_native_2_ep4.pt"

# Five pre-registered candidates, all on the same data / 4-epoch budget.
for spec in \
  "A:A_w1" \
  "B05:B_beta05_w2" \
  "B1:B_beta1_w2" \
  "B2:B_beta2_w2" \
  "C:C_aug_w2"; do
  group="${spec%%:*}"
  name="${spec#*:}"
  "$PY" src/oyc/train_generalization.py --group "$group" --workers 4 \
    --out "$OUT/runs/$name"
done

# The only model-selection input: edge_dev (150 images), all 8 heads.
DEV_ARGS=(--split edge_dev --threads 4 --out "$OUT/runs/dev_eval_all" --head official)
DEV_ARGS+=(--head "native_0=$OUT/runs/base_42/native_0_ep4.pt")
DEV_ARGS+=(--head "native_2=$OUT/runs/base_42/native_2_ep4.pt")
for name in A_w1 B_beta05_w2 B_beta1_w2 B_beta2_w2 C_aug_w2; do
  DEV_ARGS+=(--head "$name=$OUT/runs/$name/final_head.pt")
done
"$PY" src/oyc/eval_models.py "${DEV_ARGS[@]}"

# This locks the decision rule output. No improved candidate was evaluated on
# val before this step. If no candidate passes all three gates, the selection
# is native_2 plus an exploratory low-interior-error candidate.
"$PY" src/oyc/select_model.py --dev-eval "$OUT/runs/dev_eval_all" \
  --out "$OUT/runs/selection.json"

# Final evaluation uses ONLY the models frozen in selection.json's models_for_val.
mapfile -t VAL_MODELS < <("$PY" - "$OUT/runs/selection.json" <<'PY'
import json
import sys
print("\n".join(json.load(open(sys.argv[1], encoding="utf-8"))["models_for_val"]))
PY
)
FINAL_ARGS=(--split val --threads 4 --out "$OUT/runs/final_val")
for name in "${VAL_MODELS[@]}"; do
  case "$name" in
    official) FINAL_ARGS+=(--head official) ;;
    native_0) FINAL_ARGS+=(--head "native_0=$OUT/runs/base_42/native_0_ep4.pt") ;;
    native_2) FINAL_ARGS+=(--head "native_2=$OUT/runs/base_42/native_2_ep4.pt") ;;
    *) FINAL_ARGS+=(--head "$name=$OUT/runs/$name/final_head.pt") ;;
  esac
done
"$PY" src/oyc/eval_models.py "${FINAL_ARGS[@]}"

# Data tables + figures. The narrative Markdown is not regenerated: this bundle's
# 实验报告.md is the frozen write-up of THIS run. Compare the new tables to it.
"$PY" src/oyc/build_report_data.py \
  --baseline "$OUT/runs/baseline_val_eval" \
  --final-val "$OUT/runs/final_val" \
  --val-groups "$OUT/groups/val_groups.json" \
  --selection "$OUT/runs/selection.json" \
  --out "$OUT/report"
"$PY" src/oyc/render_figures.py \
  --report-dir "$OUT/report" \
  --selection "$OUT/runs/selection.json" \
  --five-ids "$OUT/report/five_ids.json" \
  --baseline-eval "$OUT/runs/baseline_val_eval" \
  --extra-image frankfurt_000001_029600 \
  --extra-image munster_000133_000019

echo "REPRODUCE_DONE $(date -Is) OUT=$OUT"
echo "Compare: $OUT/report/summary.csv vs $HERE/summary.csv"
