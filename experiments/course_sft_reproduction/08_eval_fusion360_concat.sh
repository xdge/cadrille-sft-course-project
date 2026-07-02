#!/usr/bin/env bash
set -euo pipefail
CKPT=${CKPT:-./work_dirs/concat_full_v2/checkpoint-120000}
PRED=${PRED:-./work_dirs/pred_fusion360_concat}
rm -rf "$PRED" ./work_dirs/tmp_mesh ./work_dirs/tmp_brep
mkdir -p "$PRED"
python test.py \
  --data-path ./data/cad-recode-v1.5 \
  --split fusion360_test_mesh \
  --mode pc_img_concat \
  --checkpoint-path "$CKPT" \
  --py-path "$PRED" \
  --img-cache-dir ./data/cad-recode-v1.5/img_cache_128_fusion360_test_mesh \
  --num-workers 8
python evaluate.py \
  --gt-mesh-path ./data/cad-recode-v1.5/fusion360_test_mesh \
  --pred-py-path "$PRED"
