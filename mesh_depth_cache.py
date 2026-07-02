"""Inode-frugal sharded-memmap cache of per-view mesh depth buffers.

Layout (~1k inodes for 982k meshes, vs 982k for file-per-mesh):
  <out>/index.json       : {img_size, shard_size, n_views, keys:[...ordered...]}
  <out>/shard_00000.npy  : float16 array (rows, n_views, img_size, img_size)
  <out>/shard_00001.npy  : ...
key position i -> shard i//shard_size, row i%shard_size. Builder is GPU + gated;
reader is CPU + fork-safe (numpy memmap, mmap_mode='r').

Frame ownership: this layer is FRAME-AGNOSTIC. It stores whatever render_fn(i) returns,
keyed by keys[i]; it never loads or normalizes meshes. The caller owns the frame -- the
cad-recode build wires CadRecodeDataset.get_depth, which applies the SAME
normalize_std_img + center transform get_img uses, so the depth cache cannot drift out
of the painter's frame and its keys match the image cache's keys.
"""
import json, logging, os
import numpy as np

logger = logging.getLogger(__name__)


def _shard_path(out, s):
    return os.path.join(out, f"shard_{s:05d}.npy")


def build_depth_cache(out, keys, render_fn, img_size, n_views=4, shard_size=1000):
    """Render per-view depth for each key into sharded float16 .npy. Resumable:
    a shard whose final .npy already exists is skipped. Atomic per-shard (.tmp+rename).

    keys:      ordered cache keys (== the image-cache keys; what DepthCache.get takes).
    render_fn: render_fn(i) -> (n_views, img_size, img_size) float array for keys[i].
               A render_fn that raises (or returns the wrong shape) stores an all-+inf
               sentinel row (no occlusion data, so the visibility test treats that mesh as
               "nothing occluded") plus a warning, so one bad/truncated mesh cannot crash
               a 982k build.
    """
    keys = list(keys)
    n = len(keys)
    os.makedirs(out, exist_ok=True)
    index_path = os.path.join(out, "index.json")
    new_index = {"img_size": img_size, "shard_size": shard_size, "n_views": n_views, "keys": keys}
    if os.path.exists(index_path):
        with open(index_path) as fh:
            old = json.load(fh)
        for k in ("img_size", "shard_size", "n_views"):
            if old.get(k) != new_index[k]:
                raise ValueError(
                    f"build_depth_cache: existing cache at {out} has {k}={old.get(k)!r} "
                    f"but this call uses {new_index[k]!r}; resume requires identical config "
                    f"(use a fresh out dir or matching args)")
        if old.get("keys") != keys:
            raise ValueError(
                f"build_depth_cache: existing cache at {out} has a different keys list "
                f"(len {len(old.get('keys', []))} vs {len(keys)}); resume requires the same "
                f"meshes in the same order")
    with open(index_path, "w") as fh:
        json.dump(new_index, fh)
    expected = (n_views, img_size, img_size)
    for s in range((n + shard_size - 1) // shard_size):
        final = _shard_path(out, s)
        if os.path.exists(final):
            continue
        lo, hi = s * shard_size, min((s + 1) * shard_size, n)
        arr = np.empty((hi - lo, n_views, img_size, img_size), dtype=np.float16)
        for r, idx in enumerate(range(lo, hi)):
            try:
                d = np.asarray(render_fn(idx), dtype=np.float32)
                if d.shape != expected:
                    raise ValueError(f"render_fn returned {d.shape}, expected {expected}")
                arr[r] = d.astype(np.float16)
            except Exception as e:               # one bad mesh must not kill the whole shard
                logger.warning("depth render failed for key %r: %r; storing +inf sentinel", keys[idx], e)
                arr[r] = np.float16(np.inf)
        tmp = final + ".tmp"              # np.save appends .npy -> writes tmp + ".npy"
        np.save(tmp, arr)
        os.replace(tmp + ".npy", final)   # atomic: no truncated shard on crash
    return out


class DepthCache:
    """CPU, fork-safe reader. get(key) -> (n_views, img_size, img_size) float16."""
    def __init__(self, out):
        self.out = out
        with open(os.path.join(out, "index.json")) as fh:
            meta = json.load(fh)
        self.shard_size = meta["shard_size"]
        self.pos = {key: i for i, key in enumerate(meta["keys"])}
        self._shards = {}

    def _shard(self, s):
        if s not in self._shards:
            self._shards[s] = np.load(_shard_path(self.out, s), mmap_mode="r")
        return self._shards[s]

    def get(self, key):
        i = self.pos[key]
        return np.array(self._shard(i // self.shard_size)[i % self.shard_size])   # copy out of the mmap -> writable, owns its data
