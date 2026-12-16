#!/bin/bash
# Headless TreeScope benchmark demo; prints "[demo] RESULT: PASS|FAIL".
# Environment: TREESCOPE_DATA (download cache, default /data), DEMO_OUT (outputs,
# default a new temporary directory), DEMO_SKIP_LABELS=1 (skip the label step),
# DEMO_DBCRE_TREES (number of VAT-0723M trees for the DBCRE step, 0 = all 76),
# DEMO_IOU_SCANS (number of labeled scans for evaluate_iou.py, default 5).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${TREESCOPE_DATA:-/data}"
OUT="${DEMO_OUT:-$(mktemp -d -t treescope_demo.XXXXXX)}"
mkdir -p "$OUT"
fail=0

echo "[demo] step 0: fetching TreeScope v1.0 ground truth and baselines into $DATA"
bash "$HERE/fetch_data.sh" "$DATA" || { echo "[demo] RESULT: FAIL (download)"; exit 1; }

echo "[demo] step 1: Table IV, evaluate_dbh_rmse.py on released DBCRE / SLOAM predictions"
python3 "$HERE/table4_rmse.py" "$DATA" "$OUT/table4" || fail=1

echo "[demo] step 2: DBCRE (process_tree_node.py) offline on the VAT-0723M tree clouds"
python3 "$HERE/dbcre_offline.py" "$DATA/pcds" "$DATA/measurements/VAT-0723M-gt.json" \
    "$OUT/dbcre" "${DEMO_DBCRE_TREES:-0}" > "$OUT/dbcre.log" 2>&1 || fail=1
grep '^\[dbcre\]' "$OUT/dbcre.log"
if [ -s "$OUT/dbcre/dbcre_offline_predictions.yaml" ]; then
    python3 "$HERE/../diameter_estimation/evaluate_dbh_rmse.py" "$DATA/measurements/VAT-0723M-gt.json" \
        "$OUT/dbcre/dbcre_offline_predictions.yaml" "$OUT/dbcre/results_offline.csv" \
        | sed 's/^/[dbcre] /' || fail=1
else
    echo "[dbcre] no DBH estimates produced"; fail=1
fi

if [ "${DEMO_SKIP_LABELS:-0}" != "1" ]; then
    echo "[demo] step 3: semantic labels (h5-to-labels / labels-to-h5 / evaluate_iou) on VAT-0723M"
    python3 "$HERE/labels_iou.py" "$DATA/labels/VAT-0723M.h5" "$OUT/labels" "${DEMO_IOU_SCANS:-5}" || fail=1
fi

echo "[demo] outputs in $OUT"
if [ "$fail" -eq 0 ]; then echo "[demo] RESULT: PASS"; exit 0; fi
echo "[demo] RESULT: FAIL"; exit 1
