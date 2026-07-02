#!/usr/bin/env bash
set -euo pipefail
# Anti-aliased train image cache: render at 500px and downsample to 128px inside dataset/render_p3d.
# Shard with --shard/--nshards on multiple GPUs if needed.
python scripts/prerender_images_v2.py \
  --cache ./data/cad-recode-v1.5/img_cache_v2 \
  --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
