"""Sharded v2 prerender with scan-progress instrumentation."""
import os, sys, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dataset import CadRecodeDataset, ensure_cache_manifest

ap = argparse.ArgumentParser()
ap.add_argument('--cache', default='./data/cad-recode-v1.5/img_cache_v2')
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--nshards', type=int, default=1)
ap.add_argument('--adopt-existing-cache', action='store_true')
a = ap.parse_args()
os.makedirs(a.cache, exist_ok=True)
ensure_cache_manifest(a.cache, 'pytorch3d', 128, 4, adopt_existing=a.adopt_existing_cache)
ds = CadRecodeDataset(root_dir='./data/cad-recode-v1.5', split='train', n_points=256,
    normalize_std_pc=100, noise_scale_pc=0.01, img_size=128, normalize_std_img=200,
    noise_scale_img=-1, num_imgs=4, mode='img')
n = len(ds.annotations)
print(f'shard {a.shard}/{a.nshards} over {n} models, cache={a.cache}', flush=True)
done = skipped = fail = 0
for i in range(a.shard, n, a.nshards):
    if i % 50000 < a.nshards:
        print(f'shard {a.shard}: scan i={i} done={done} skipped={skipped}', flush=True)
    key = ds.annotations[i]['mesh_path'].rsplit('.', 1)[0].replace('/', '_')
    out = os.path.join(a.cache, key + '.png')
    if os.path.exists(out):
        skipped += 1
        continue
    try:
        ds[i]['video'][0].save(out + '.tmp', format='PNG')   # explicit format: PIL can't infer
        os.replace(out + '.tmp', out)                        # from .tmp. atomic: no truncated PNG
        done += 1
    except Exception as e:
        fail += 1
        print('FAIL', i, key, repr(e), flush=True)
    if done and done % 2000 == 0:
        print(f'shard {a.shard}: {done} rendered, at i={i}/{n}', flush=True)
print(f'SHARD_{a.shard}_DONE rendered={done} skipped={skipped} fail={fail}', flush=True)
if fail:
    raise SystemExit(f'shard {a.shard}: {fail} tiles FAILED to render')
