#!/usr/bin/env bash
# RTW adapter v1 (jackets batch01): train, infer every epoch checkpoint on the jackets test set,
# then score the zero-shot baseline and each checkpoint (baseline first, checkpoints compared to it).
# Prerequisite: outputs/test_rtw_base_zeroshot.json (base model, no adapter, same test manifest).
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/run_$(date +%Y%m%d_%H%M).log; mkdir -p outputs/logs outputs/reports
exec > >(tee -a "$LOG") 2>&1

NEW=qwen3vl_rtw_v1; CFG=configs/model_rtw.yaml
TEST=data/splits_rtw/test_manifest.csv; GT=data/splits_rtw/test_labels.json
BASE=rtw_base_zeroshot; P=rtw1
FIELDS=closure,collar,sleeve_length,model_details,finishing,embellishments,material,pattern

echo "== $(date) training $NEW"
python scripts/train_qwen3vl.py --config "$CFG"

for ck in $(ls -d models/$NEW/checkpoint-* | sort -t- -k2 -n); do
  tag=${NEW}_$(basename "$ck")
  echo "== $(date) inference $ck"
  python scripts/infer.py --manifest "$TEST" --adapter "$ck" --output "outputs/test_${tag}.json"
done

echo "== $(date) scoring"
python scripts/eval_heldout.py --predictions outputs/test_${BASE}.json --ground-truth "$GT" \
  --manifest "$TEST" --value-fields "$FIELDS" \
  --out-report outputs/reports/${P}_${BASE}.json --errors-csv outputs/reports/errors_${P}_${BASE}.csv
for f in $(ls outputs/test_${NEW}_checkpoint-*.json | sort -t- -k2 -n); do
  tag=$(basename "$f" .json); tag=${tag#test_}
  python scripts/eval_heldout.py --predictions "$f" --ground-truth "$GT" \
    --manifest "$TEST" --value-fields "$FIELDS" \
    --out-report outputs/reports/${P}_${tag}.json --errors-csv outputs/reports/errors_${P}_${tag}.csv \
    --compare outputs/reports/${P}_${BASE}.json
done
echo "== $(date) done"
