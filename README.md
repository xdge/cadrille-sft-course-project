# Cadrille SFT Reproduction for Course Report

**Course report title:** *Parametric CAD Reconstruction Driven by Point Clouds and Multi-View Images: Reproduction and Extension Experiments of Cadrille*

**Author:** Ge Xiaodong, Fudan University

**Code repository:** after uploading this folder to GitHub, replace this line with the final URL, for example:
`https://github.com/xdge1996/cadrille-sft-course-reproduction`.

This repository is a cleaned course-reproduction project extracted from a larger point-cloud/image/mesh fusion research codebase. It keeps only the code paths needed by the course paper:

1. Cadrille supervised fine-tuning (SFT) reproduction;
2. point-cloud-only and multi-view-image-only baselines;
3. point-cloud + multi-view-image sequence concatenation (`pc_img_concat`);
4. anti-aliased PyTorch3D multi-view image cache;
5. DeepCAD and Fusion360 inference/evaluation.

It intentionally does **not** include the later research tracks on mesh-native input, view-painting, geometry-aware fusion, or online RL fine-tuning, because those experiments are outside the scope of the submitted course report.

---

## 1. Project structure

```text
.
├── cadrille.py                    # Qwen2-VL based Cadrille model with point-token injection
├── dataset.py                     # CAD-Recode / DeepCAD / Fusion360 dataset and pc/img/concat modes
├── train.py                       # SFT training entry point, patched for course experiments
├── test.py                        # CadQuery generation / inference
├── evaluate.py                    # IoU / Chamfer evaluation by executing predicted CadQuery
├── render_p3d.py                  # PyTorch3D renderer with supersampling + anti-aliasing
├── scripts/
│   ├── prerender_images_v2.py     # anti-aliased train image-cache builder
│   ├── build_eval_img_cache.py    # anti-aliased eval image-cache builder
│   └── with_xvfb.sh               # optional headless wrapper if Open3D rendering is used
├── experiments/course_sft_reproduction/
│   ├── 01_build_train_img_cache_v2.sh
│   ├── 02_train_pc_full.sh
│   ├── 03_train_img_full_v2.sh
│   ├── 04_train_concat_full_v2.sh
│   ├── 05_build_eval_img_cache_deepcad.sh
│   ├── 06_build_eval_img_cache_fusion360.sh
│   ├── 07_eval_deepcad_concat.sh
│   ├── 08_eval_fusion360_concat.sh
│   └── 09_train_smallscale_concat.sh
├── data/README.md                 # expected dataset layout
├── requirements-minimal.txt       # minimal Python dependency list
└── requirements_freeze.txt        # original environment freeze from the research codebase
```

---

## 2. Environment

The experiments were designed for a CUDA GPU environment. The full-scale setting uses a Qwen2-VL-2B backbone and is expected to require a high-memory GPU such as an A100/H100 80GB class card.

Recommended core dependencies:

```bash
conda create -n cad-course python=3.10 -y
conda activate cad-course

# Install PyTorch matching your CUDA version first.
# Example only; adjust according to your CUDA driver:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies.
pip install -r requirements-minimal.txt

# Install PyTorch3D according to your CUDA/PyTorch version.
# See https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md
```

For strict reproduction on the original server, use `requirements_freeze.txt` as a reference. PyTorch3D and FlashAttention often need version-specific installation; if `flash_attention_2` is unavailable, run with `--attn-implementation sdpa`.

---

## 3. Data preparation

Expected dataset root:

```text
data/
└── cad-recode-v1.5/
    ├── train/
    │   ├── batch_00/
    │   │   ├── 0.py
    │   │   ├── 0.stl
    │   │   └── ...
    │   └── ...
    ├── val/
    │   ├── 0.py
    │   ├── 0.stl
    │   └── ...
    ├── train.pkl
    ├── val.pkl
    ├── deepcad_test_mesh/
    │   ├── 0.stl
    │   └── ...
    └── fusion360_test_mesh/
        ├── 0.stl
        └── ...
```

The expected datasets are:

- CAD-Recode v1.5 train/val for SFT;
- DeepCAD test meshes for in-domain evaluation;
- Fusion360 test meshes for zero-shot cross-dataset evaluation.

The dataset download links and original layout are described in `data/README.md`.

---

## 4. Anti-aliased multi-view image cache

The course report found that low-resolution direct 128px PyTorch3D rendering hurts image-only performance because CAD boundaries, holes, and small structures become jagged. This repository uses an anti-aliased cache: render with a supersampling size of 500px and downsample to 128px.

Build the train image cache:

```bash
bash experiments/course_sft_reproduction/01_build_train_img_cache_v2.sh
```

For sharded rendering:

```bash
SHARD=0 NSHARDS=8 bash experiments/course_sft_reproduction/01_build_train_img_cache_v2.sh
SHARD=1 NSHARDS=8 bash experiments/course_sft_reproduction/01_build_train_img_cache_v2.sh
# ... run all shards
```

Build evaluation caches:

```bash
bash experiments/course_sft_reproduction/05_build_eval_img_cache_deepcad.sh
bash experiments/course_sft_reproduction/06_build_eval_img_cache_fusion360.sh
```

---

## 5. Training commands

### 5.1 Full-scale point-cloud branch

```bash
bash experiments/course_sft_reproduction/02_train_pc_full.sh
```

Equivalent command:

```bash
python train.py \
  --mode pc \
  --init-checkpoint Qwen/Qwen2-VL-2B-Instruct \
  --max-steps 120000 \
  --lr 2e-4 \
  --warmup-steps 1000 \
  --log-path ./work_dirs/joint_full_v2_pc
```

### 5.2 Full-scale image branch with anti-aliased cache

```bash
bash experiments/course_sft_reproduction/03_train_img_full_v2.sh
```

Equivalent command:

```bash
python train.py \
  --mode img \
  --init-checkpoint Qwen/Qwen2-VL-2B-Instruct \
  --max-steps 120000 \
  --lr 2e-4 \
  --warmup-steps 1000 \
  --img-cache-dir ./data/cad-recode-v1.5/img_cache_v2 \
  --log-path ./work_dirs/joint_full_v2_img
```

### 5.3 Full-scale point-cloud + image concat

```bash
bash experiments/course_sft_reproduction/04_train_concat_full_v2.sh
```

Equivalent command:

```bash
python train.py \
  --mode pc_img_concat \
  --init-checkpoint Qwen/Qwen2-VL-2B-Instruct \
  --max-steps 120000 \
  --lr 2e-4 \
  --warmup-steps 1000 \
  --img-cache-dir ./data/cad-recode-v1.5/img_cache_v2 \
  --log-path ./work_dirs/concat_full_v2
```

### 5.4 Small-scale validation used during development

The course report also reports a 300k-subset / 40k-step validation experiment:

```bash
bash experiments/course_sft_reproduction/09_train_smallscale_concat.sh
```

This is intended for validating the data path and the concat hypothesis before full-scale training.

---

## 6. Inference and evaluation

Inference generates predicted CadQuery `.py` files. Evaluation executes those files, converts them to geometry, and computes IoU and Chamfer Distance.

### 6.1 DeepCAD concat evaluation

```bash
CKPT=./work_dirs/concat_full_v2/checkpoint-120000 \
  bash experiments/course_sft_reproduction/07_eval_deepcad_concat.sh
```

### 6.2 Fusion360 concat evaluation

```bash
CKPT=./work_dirs/concat_full_v2/checkpoint-120000 \
  bash experiments/course_sft_reproduction/08_eval_fusion360_concat.sh
```

Manual example:

```bash
python test.py \
  --data-path ./data/cad-recode-v1.5 \
  --split deepcad_test_mesh \
  --mode pc_img_concat \
  --checkpoint-path ./work_dirs/concat_full_v2/checkpoint-120000 \
  --py-path ./work_dirs/pred_deepcad_concat \
  --img-cache-dir ./data/cad-recode-v1.5/img_cache_128_deepcad_test_mesh \
  --num-workers 8

python evaluate.py \
  --gt-mesh-path ./data/cad-recode-v1.5/deepcad_test_mesh \
  --pred-py-path ./work_dirs/pred_deepcad_concat
```

---

## 7. Experiment summary from the course report

### 7.1 Small-scale reproduction validation

| Setting | DeepCAD result |
|---|---:|
| Joint, point cloud | IoU 82.9 / CD 0.220 |
| Joint, image | IoU 80.4 / CD 0.242 |
| Point cloud + image concat | IoU 85.4 / CD 0.209 |

### 7.2 Full-scale Cadrille SFT reproduction

| Setting | DeepCAD result |
|---|---:|
| Cadrille paper SFT, point cloud | IoU 87.1 / CD 0.18 |
| Cadrille paper SFT, image | IoU 86.1 / CD 0.18 |
| Reproduction V1, point cloud | IoU 86.8 / CD 0.186 |
| Reproduction V1, image, direct PyTorch3D 128px | IoU 84.4 / CD 0.196 |
| Reproduction V2, point cloud | IoU 86.9 / CD 0.185 |
| Reproduction V2, image, anti-aliased cache | IoU 85.6 / CD 0.191 |

### 7.3 Point-cloud + multi-view concat

| Dataset | Baseline | Concat result |
|---|---:|---:|
| DeepCAD | best single modality: 86.9 / 0.185 | 87.8 / 0.175 |
| Fusion360 | best single modality: 80.2 / 0.203 | 81.2 / 0.186 |

### 7.4 Anti-aliasing ablation

| Setting | V1 direct 128px | V2 anti-aliased cache | Change |
|---|---:|---:|---:|
| DeepCAD image-only | 84.4 / 0.196 | 85.6 / 0.191 | +1.2 IoU |
| DeepCAD concat | 87.7 / 0.176 | 87.8 / 0.175 | +0.1 IoU |
| Fusion360 concat | 81.0 / 0.190 | 81.2 / 0.186 | +0.2 IoU |

Main conclusion: point-cloud input largely reproduces the Cadrille SFT result; anti-aliased rendering improves the image branch; simple point-cloud + multi-view token concatenation consistently outperforms the best single modality on both DeepCAD and Fusion360.

---

## 8. Modes used in this reproduction

The relevant dataset modes are implemented in `dataset.py`:

- `pc`: returns point cloud only;
- `img`: returns 4-view rendered images only;
- `pc_img`: randomly samples either point cloud or image per example;
- `pc_img_concat`: returns both point cloud and multi-view images for the same CAD model;
- `pc_img_mix3`: randomly samples pc-only, img-only, or pc+img concat.

The course report focuses on `pc`, `img`, and `pc_img_concat`.

---

## 9. Notes and limitations

- The repository reproduces only the SFT stage. It does not reproduce Cadrille's online reinforcement learning stage.
- Reported results assume the same CAD-Recode / DeepCAD / Fusion360 splits and comparable GPU environment.
- Full-scale training is expensive. The small-scale 300k / 40k run is useful for checking code paths but should not be treated as the final result.
- Evaluation requires working CadQuery and mesh/boolean dependencies. If IoU computation fails, check the CadQuery/manifold/trimesh installation first.

---

## 10. Citation

This project is based on Cadrille:

```bibtex
@article{kolodiazhnyi2025cadrille,
  title={cadrille: Multi-modal CAD Reconstruction with Online Reinforcement Learning},
  author={Maksim Kolodiazhnyi and Denis Tarasov and Dmitrii Zhemchuzhnikov and Alexander Nikulin and Ilya Zisman and Anna Vorontsova and Anton Konushin and Vladislav Kurenkov and Danila Rukhovich},
  journal={arXiv preprint arXiv:2505.22914},
  year={2025}
}
```
