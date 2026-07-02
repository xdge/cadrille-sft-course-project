#!/usr/bin/env bash
set -euo pipefail
# Small-scale verification used in the report: use a prefix subset and shorter training.
python train.py \
  --mode pc_img_concat \
  --init-checkpoint Qwen/Qwen2-VL-2B-Instruct \
  --n-train-samples 300000 \
  --max-steps 40000 --lr 2e-4 --warmup-steps 1000 \
  --img-cache-dir ./data/cad-recode-v1.5/img_cache_v2 \
  --log-path ./work_dirs/concat_300k_40k
