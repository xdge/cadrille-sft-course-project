"""Build an EVAL-split image cache so img/pc_img/pc_img_mesh eval can read PNGs with
num_workers>0 instead of the single-threaded live render (test.py:340-342 -> eff_workers=0).

Pixels MUST match the live eval render (test.py renders on GPU, num-workers 0), so this uses the
SAME dataset constructor test.py uses for eval (test.py:300-310): noise_scale_pc=None (NO
mesh-vertex noise; the train prerender uses 0.01, which would render noised images), num_imgs=4,
normalize_std_img=200, noise_scale_img=-1. Run on a GPU (CUDA) for fidelity vs img_cache_v2.
Sharded for parallelism. Key matches test.py's get_img lookup (mesh_path stem, '/'->'_').

Usage (per split, on a free GPU):
  CUDA_VISIBLE_DEVICES=<g> python experiments/_shared/build_eval_img_cache.py \
    --split deepcad_test_mesh --cache <BK>/data/cad-recode-v1.5/img_cache_128_deepcad_test_mesh
"""
import os, sys, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import CadRecodeDataset, ensure_cache_manifest

ap = argparse.ArgumentParser()
ap.add_argument('--split', required=True)         # deepcad_test_mesh / fusion360_test_mesh / mcb_test_mesh
ap.add_argument('--cache', required=True)
ap.add_argument('--root', default='./data/cad-recode-v1.5')
ap.add_argument('--img-size', type=int, default=128)
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--nshards', type=int, default=1)
a = ap.parse_args()

os.makedirs(a.cache, exist_ok=True)
ensure_cache_manifest(a.cache, 'pytorch3d', a.img_size, 4)
ds = CadRecodeDataset(root_dir=a.root, split=a.split, n_points=256,
                      normalize_std_pc=100, noise_scale_pc=None, img_size=a.img_size,
                      normalize_std_img=200, noise_scale_img=-1, num_imgs=4, mode='img')
n = len(ds.annotations)
print(f'shard {a.shard}/{a.nshards} over {n} models, split={a.split} cache={a.cache}', flush=True)
done = skipped = fail = 0
for i in range(a.shard, n, a.nshards):
    key = ds.annotations[i]['mesh_path'].rsplit('.', 1)[0].replace('/', '_')
    out = os.path.join(a.cache, key + '.png')
    if os.path.exists(out):
        skipped += 1
        continue
    try:
        ds[i]['video'][0].save(out + '.tmp', format='PNG')
        os.replace(out + '.tmp', out)
        done += 1
    except Exception as e:
        fail += 1
        print('FAIL', i, key, repr(e), flush=True)
    if done and done % 1000 == 0:
        print(f'shard {a.shard}: {done} rendered at i={i}/{n}', flush=True)
print(f'SHARD_{a.shard}_DONE split={a.split} rendered={done} skipped={skipped} fail={fail}', flush=True)
if fail:
    raise SystemExit(f'{fail} tiles FAILED on split {a.split}')
