#!/usr/bin/env bash
set -euo pipefail
python train.py \
  --mode pc_img_concat \
  --init-checkpoint Qwen/Qwen2-VL-2B-Instruct \
  --max-steps 120000 --lr 2e-4 --warmup-steps 1000 \
  --img-cache-dir ./data/cad-recode-v1.5/img_cache_v2 \
  --log-path ./work_dirs/concat_full_v2
