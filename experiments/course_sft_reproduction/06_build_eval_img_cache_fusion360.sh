#!/usr/bin/env bash
set -euo pipefail
python scripts/build_eval_img_cache.py \
  --split fusion360_test_mesh \
  --cache ./data/cad-recode-v1.5/img_cache_128_fusion360_test_mesh \
  --root ./data/cad-recode-v1.5 \
  --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
