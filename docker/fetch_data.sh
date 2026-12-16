#!/bin/bash
# Download the small TreeScope v1.0 files the demo needs into $1 (default
# $TREESCOPE_DATA). Existing files are kept, so a mounted volume acts as cache.
#   baseline/*.yaml           released DBCRE / SLOAM DBH predictions (~15 KB)
#   measurements/*-gt.json    field-measured DBH ground truth (~70 KB)
#   pcds/VAT-0723M-*.pcd      76 individual tree clouds (~10 MB)
#   labels/VAT-0723M.h5       manual semantic labels (103 MB, unless DEMO_SKIP_LABELS=1)
set -euo pipefail
DEST="${1:-${TREESCOPE_DATA:-/data}}"
BASE="${TREESCOPE_URL:-https://test.treescope.org/Treescope/Treescope_v1.0_DIST}"
mkdir -p "$DEST/baseline" "$DEST/measurements" "$DEST/pcds" "$DEST/labels"

get() {  # get <remote path> <local file>
    if [ ! -s "$2" ]; then
        curl -sSfL --retry 3 -m 600 -o "$2.part" "$BASE/$1" && mv "$2.part" "$2"
    fi
}

for f in VAT-0723/baseline/VAT-0723-DBCRE.yaml VAT-0723/baseline/VAT-0723-SLOAM.yaml \
         VAT-1022/baseline/VAT-1022U-DBCRE.yaml VAT-1022/baseline/VAT-1022U-SLOAM.yaml \
         UCM-0523/baseline/UCM-0523U-DBCRE.yaml UCM-0523/baseline/UCM-0523U-SLOAM.yaml \
         UCM-0523/baseline/UCM-0523M-DBCRE.yaml UCM-0523/baseline/UCM-0523M-SLOAM.yaml \
         UCM-0323/baseline/UCM-0323M-01-DBCRE.yaml UCM-0323/baseline/UCM-0323M-01-SLOAM.yaml; do
    get "$f" "$DEST/baseline/$(basename "$f")"
done
for f in VAT-0723/ground_truth/measurements/VAT-0723M-gt.json \
         VAT-1022/ground_truth/measurements/VAT-1022-gt.json \
         UCM-0523/ground_truth/measurements/UCM-0523U-gt.json \
         UCM-0523/ground_truth/measurements/UCM-0523M-gt.json \
         UCM-0323/ground_truth/measurements/UCM-0323M-01-gt.json; do
    get "$f" "$DEST/measurements/$(basename "$f")"
done

# Individual tree clouds: the file names are the keys of VAT-0723M-gt.json.
python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))))' \
    "$DEST/measurements/VAT-0723M-gt.json" | while read -r tree; do
    get "VAT-0723/ground_truth/pcds/$tree.pcd" "$DEST/pcds/$tree.pcd"
done

if [ "${DEMO_SKIP_LABELS:-0}" != "1" ]; then
    get VAT-0723/ground_truth/labels/VAT-0723M.h5 "$DEST/labels/VAT-0723M.h5"
fi
echo "[fetch] data ready in $DEST: $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1)"
