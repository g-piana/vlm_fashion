#!/usr/bin/env bash
# RTW adapter v2 (jackets batch01, cleaned labels + revised guidelines): train, infer every epoch checkpoint,
# then score on the CURRENT test labels: zero-shot and v1 ckpt-84 (existing prediction files, not re-inferred,
# because inference builds the prompt live and v1 was trained on the old one), then each v2 checkpoint
# compared with v1 ckpt-84.
# Prerequisites: configs/model_rtw.yaml output_dir = models/qwen3vl_rtw_v2; prepare_dataset re-run after
# the guideline edits; outputs/test_rtw_base_zeroshot.json and outputs/test_qwen3vl_rtw_v1_checkpoint-84.json.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/run_$(date +%Y%m%d_%H%M).log; mkdir -p outputs/logs outputs/reports
exec > >(tee -a "$LOG") 2>&1

NEW=qwen3vl_rtw_v2; CFG=configs/model_rtw.yaml
TEST=data/splits_rtw/test_manifest.csv; GT=data/splits_rtw/test_labels.json
BASE=rtw_base_zeroshot; PREV=qwen3vl_rtw_v1_checkpoint-84; P=rtw2
FIELDS=closure,collar,sleeve_length,model_details,finishing,embellishments,material,pattern

grep -q "models/$NEW\"" "$CFG" || { echo "set training.output_dir to models/$NEW in $CFG first"; exit 1; }
for f in outputs/test_${BASE}.json outputs/test_${PREV}.json; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done

score() {  # score <predictions tag> [compare report]
  python scripts/eval_heldout.py --predictions "outputs/test_$1.json" --ground-truth "$GT" \
    --manifest "$TEST" --value-fields "$FIELDS" \
    --out-report "outputs/reports/${P}_$1.json" --errors-csv "outputs/reports/errors_${P}_$1.csv" \
    ${2:+--compare "$2"}
}

echo "== $(date) scoring references on current labels"
score "$BASE"
score "$PREV" "outputs/reports/${P}_${BASE}.json"

echo "== $(date) training $NEW"
python scripts/train_qwen3vl.py --config "$CFG"

for ck in $(ls -d models/$NEW/checkpoint-* | sort -t- -k2 -n); do
  tag=${NEW}_$(basename "$ck")
  echo "== $(date) inference $ck"
  python scripts/infer.py --manifest "$TEST" --adapter "$ck" --output "outputs/test_${tag}.json"
  score "$tag" "outputs/reports/${P}_${PREV}.json"
done
echo "== $(date) done"
