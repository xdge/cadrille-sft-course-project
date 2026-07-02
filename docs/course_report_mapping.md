# Mapping from course report to this repository

This cleaned repository keeps the code needed for the course report experiments:

| Course report section | Repository files |
|---|---|
| Cadrille SFT reproduction | `train.py`, `cadrille.py`, `dataset.py` |
| Point-cloud branch | `dataset.py` mode `pc`, `experiments/course_sft_reproduction/02_train_pc_full.sh` |
| Multi-view image branch | `dataset.py` mode `img`, `scripts/prerender_images_v2.py`, `03_train_img_full_v2.sh` |
| Point-cloud + multi-view concat | `dataset.py` mode `pc_img_concat`, `04_train_concat_full_v2.sh` |
| Anti-aliased rendering cache | `render_p3d.py`, `scripts/prerender_images_v2.py`, `scripts/build_eval_img_cache.py` |
| Inference | `test.py` |
| IoU/CD evaluation | `evaluate.py` |

Removed from the cleaned project: mesh-native input, view-painting, geometry-aware fusion, rich operation grounding, and RL fine-tuning scripts.
