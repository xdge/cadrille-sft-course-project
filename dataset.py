import os
import pickle
import json
import hashlib
from datetime import datetime, timezone
try:
    import open3d  # only needed for the legacy open3d render backend
except Exception:  # e.g. missing libGL on headless boxes
    open3d = None
import trimesh
import skimage
import numpy as np
from PIL import Image, ImageOps

import torch
from torch.utils.data import Dataset
from pytorch3d.ops import sample_farthest_points


CACHE_MANIFEST_NAME = 'cache_manifest.json'


def cache_manifest_spec(render_backend, img_size, num_imgs):
    """The fields that actually change cached pixels. supersample is derived from
    img_size (img_size*500//128) so it is bound to the protocol, not a hidden default."""
    return {
        'cache_format': 1,
        'render_backend': render_backend,
        'img_size': int(img_size),
        'num_imgs': int(num_imgs),
        'supersample_size': int(img_size) * 500 // 128,
        'protocol': 'fronts4_border3_white_uphalfflip',
    }


def write_cache_manifest(cache_dir, render_backend, img_size, num_imgs):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, CACHE_MANIFEST_NAME)
    # atomic write: sharded prerenders all call ensure_cache_manifest against the same dir, so a
    # plain open('w')+dump exposes a truncated-file window where another shard's json.load aborts.
    # Per-process temp + os.replace means a reader always sees a complete (old or new) manifest.
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        json.dump(cache_manifest_spec(render_backend, img_size, num_imgs), f, sort_keys=True, indent=2)
    os.replace(tmp, path)


def verify_cache_manifest(cache_dir, render_backend, img_size, num_imgs):
    """Fail closed: refuse to consume an image cache whose manifest is missing or
    does not match the requested renderer/size/protocol (prevents silent v1/v2 mixing)."""
    path = os.path.join(cache_dir, CACHE_MANIFEST_NAME)
    expected = cache_manifest_spec(render_backend, img_size, num_imgs)
    if not os.path.exists(path):
        raise RuntimeError(
            f'img cache {cache_dir!r} has no {CACHE_MANIFEST_NAME}; refusing a cache of unknown '
            f'provenance. Re-prerender (writes a manifest) or pass img_cache_dir=None.')
    with open(path) as f:
        found = json.load(f)
    # Compare ONLY the gate-identity spec fields, not the whole dict: a manifest may also carry
    # informational provenance (split / counts / completion_timestamp / file_list_sha256 written by
    # finalize_cache_manifest), which must NOT affect cache acceptance -- and pre-provenance
    # manifests (spec-only) must still verify. A spec field missing from `found` reads as None and
    # correctly mismatches (unknown provenance), so v1/v2 mixing is still rejected.
    found_spec = {k: found.get(k) for k in expected}
    if found_spec != expected:
        raise RuntimeError(
            f'img cache {cache_dir!r} manifest mismatch.\n  expected: {expected}\n  found:    {found_spec}\n'
            f'Refusing to mix renderer/size/protocol.')


def ensure_cache_manifest(cache_dir, render_backend, img_size, num_imgs, adopt_existing=False):
    """Safe manifest write for prerender. Stamp ONLY a fresh (PNG-less) cache, or one whose
    manifest already matches. Refuse to bless a non-empty cache of unknown/mismatched provenance
    (otherwise re-running a prerender over an old v1 cache would falsely label it v2 and skip every
    incompatible PNG). adopt_existing=True overrides, for callers that have checked the pixels."""
    os.makedirs(cache_dir, exist_ok=True)
    has_png = any(f.endswith('.png') for f in os.listdir(cache_dir))
    if os.path.exists(os.path.join(cache_dir, CACHE_MANIFEST_NAME)):
        verify_cache_manifest(cache_dir, render_backend, img_size, num_imgs)  # raises on mismatch
        return
    if has_png and not adopt_existing:
        raise RuntimeError(
            f'cache dir {cache_dir!r} already has PNGs but no {CACHE_MANIFEST_NAME}: refusing to stamp '
            f'a manifest onto a cache of unknown provenance (could falsely bless a v1 cache as v2). '
            f'Render into a fresh dir, or pass --adopt-existing-cache after verifying the images match.')
    write_cache_manifest(cache_dir, render_backend, img_size, num_imgs)


def finalize_cache_manifest(cache_dir, split=None, expected_count=None, expected_keys=None):
    """Run ONCE after a (possibly sharded) prerender completes: merge informational provenance INTO
    the existing manifest -- which split, present image count, a completion timestamp, a cheap
    coverage fingerprint (sha256 of the sorted PNG filename list: captures WHICH samples are cached,
    not their bytes, so it stays fast on ~1M files), and a completeness verdict. These fields are
    deliberately NOT part of the verify_cache_manifest gate (it compares only the cache_manifest_spec
    identity), so they add auditable provenance without affecting cache acceptance.

    Completeness has TWO strengths, and the field name states which you got:
      * `expected_keys` given (the expected '<key>.png' names, derived from the split annotations
        exactly as the runtime loader derives keys) -> a SET MEMBERSHIP check: records
        `missing_count` / `extra_count` and `complete = (missing_count == 0)`. `expected_count` is
        the number of DISTINCT expected tiles (keys are set-deduplicated, so it can be < the raw
        annotation count if two mesh_paths collide to one PNG name). The membership verdict matches
        the runtime loader's per-key gate; note that gate only checks the first `n_eff` (n_samples)
        annotations, so for a SUBSET cache `complete` here reflects FULL-split coverage, not the
        n_eff prefix.
      * only `expected_count` given -> a weaker COUNT check: records `count_complete =
        (num_files >= expected_count)`. A right count can still be the WRONG files, so this path
        deliberately does NOT emit `complete` -- an audit must not mistake count parity for coverage.
    Stale completeness keys from a prior finalize are cleared first so a re-run never leaves a
    contradictory mix (e.g. an old set-based `complete` next to a new count-only verdict).

    Atomic write (per-pid temp + os.replace); returns the provenance block it wrote."""
    path = os.path.join(cache_dir, CACHE_MANIFEST_NAME)
    if not os.path.exists(path):                          # fail-closed like verify/ensure (not a raw IOError)
        raise RuntimeError(
            f'finalize_cache_manifest: {cache_dir!r} has no {CACHE_MANIFEST_NAME}; stamp the spec first '
            f'(run the prerender or ensure_cache_manifest), then re-run with --finalize.')
    with open(path) as f:                                 # preserve the existing spec fields
        manifest = json.load(f)
    names = sorted(f for f in os.listdir(cache_dir) if f.endswith('.png'))
    provenance = {
        'split': split,
        'num_files': len(names),
        'completion_timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'file_list_sha256': hashlib.sha256('\n'.join(names).encode()).hexdigest(),
    }
    if expected_keys is not None:                         # authoritative SET check (== runtime gate)
        present = set(names)
        expected_set = set(expected_keys)
        provenance['expected_count'] = len(expected_set)
        provenance['missing_count'] = len(expected_set - present)
        provenance['extra_count'] = len(present - expected_set)
        provenance['complete'] = provenance['missing_count'] == 0
    elif expected_count is not None:                      # weaker COUNT-only knowledge
        provenance['expected_count'] = expected_count
        provenance['count_complete'] = len(names) >= expected_count
    # forward-compat guard: provenance must never shadow a gate (spec) key, else a stale provenance
    # value could later be compared by verify_cache_manifest as if it were the spec value.
    _overlap = provenance.keys() & cache_manifest_spec('', 0, 0).keys()
    if _overlap:
        raise RuntimeError(f'finalize provenance keys {_overlap} overlap cache_manifest_spec keys')
    for _stale in ('complete', 'count_complete', 'missing_count', 'extra_count', 'expected_count'):
        manifest.pop(_stale, None)                        # clear prior verdict before re-stamping
    manifest.update(provenance)
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f:
        json.dump(manifest, f, sort_keys=True, indent=2)
    os.replace(tmp, path)
    return provenance


def _pc_feature_set():
    # Which mesh-derived channels to append to xyz. '1' and 'both' are equivalent
    # (back-compat with the original boolean L0 flag). Fails closed on unrecognized
    # values so a hand-typed typo cannot silently train the plain-pc baseline.
    # Must stay in lockstep with cadrille._pc_feature_set (asserted in test_pc_features).
    v = (os.environ.get('CADRILLE_PC_FEATURES') or '').strip().lower()
    if v in ('', '0', 'off'):
        return 'off'
    if v in ('1', 'both'):
        return 'both'
    if v in ('normals', 'curvature'):
        return v
    if v in ('rich', 'all'):
        return 'rich'
    raise ValueError(
        f"CADRILLE_PC_FEATURES={v!r} unrecognized; use off/0, both/1, normals, curvature, or rich")


def mesh_to_point_cloud(mesh, n_points, n_pre_points=8192, with_features=False, feature_set=None):
    # feature_set in {'off','normals','curvature','both'} selects the appended channels.
    # When feature_set is None it derives from with_features (with_features=False -> 'off',
    # True -> 'both') so the historical boolean callers stay byte-identical.
    if feature_set is None:
        feature_set = 'both' if with_features else 'off'
    vertices, faces = trimesh.sample.sample_surface(mesh, n_pre_points)
    _, ids = sample_farthest_points(torch.tensor(vertices).unsqueeze(0), K=n_points)
    ids = ids[0].numpy()
    if feature_set == 'off':
        # byte-identical to the historical baseline (xyz only, original dtype)
        vertices = vertices[ids]
        return np.asarray(vertices)
    # feature branch: per-point surface normal + normal-dispersion curvature
    pre_points = np.asarray(vertices, dtype=np.float32)                       # (n_pre, 3)
    pre_normals = np.asarray(mesh.face_normals[faces], dtype=np.float32)      # (n_pre, 3), unit
    sel_points = pre_points[ids]
    sel_normals = pre_normals[ids]
    if feature_set == 'normals':
        return np.concatenate([sel_points, sel_normals], axis=1).astype(np.float32)
    # curvature = normal dispersion over kNN among the pre-sampled points
    d = torch.cdist(torch.tensor(sel_points), torch.tensor(pre_points))      # (n_sel, n_pre)
    k = int(min(16, pre_points.shape[0]))
    knn = d.topk(k, largest=False).indices.numpy()                           # (n_sel, k)
    cos = (pre_normals[knn] * sel_normals[:, None, :]).sum(-1)               # (n_sel, k); normals unit
    curv = np.clip(1.0 - cos.mean(axis=1), 0.0, 1.0).astype(np.float32)      # (n_sel,)
    if feature_set == 'curvature':
        return np.concatenate([sel_points, curv[:, None]], axis=1).astype(np.float32)
    if feature_set == 'rich':
        # 'rich' = the 'both' channels + dihedral-sharpness[1] + dist-to-sharp-edge[1] (N x 9).
        # The first 7 cols are computed identically to 'both' (so rich[:, :7] == both byte-for-byte);
        # the two added channels match the L1 tokenizer's sample_surface_with_features
        # (mesh_tokenizer/sampler.py) so the pc branch and the learned encoder see the same signal.
        from mesh_tokenizer.sampler import (_face_dihedral_sharpness,
                                            _sharp_edge_segments, _dense_sample_segments)
        face_sharp = _face_dihedral_sharpness(mesh)                      # (n_faces,) radians
        sel_sharp = face_sharp[faces][ids].astype(np.float32)           # (n_sel,)
        ext = float(np.max(mesh.bounding_box.extents)) or 1.0           # scale-invariant dist
        segs = _sharp_edge_segments(mesh)
        if segs is None:
            sel_dist = np.ones(len(ids), dtype=np.float32)             # no sharp edge -> max (1.0)
        else:
            from scipy.spatial import cKDTree
            edge_pts = _dense_sample_segments(segs, max_total=8192)
            sel_dist = np.clip(cKDTree(edge_pts).query(sel_points)[0] / ext,
                               0.0, 1.0).astype(np.float32)
        return np.concatenate([sel_points, sel_normals, curv[:, None],
                               sel_sharp[:, None], sel_dist[:, None]], axis=1).astype(np.float32)
    return np.concatenate([sel_points, sel_normals, curv[:, None]], axis=1).astype(np.float32)


def mesh_to_image(mesh, camera_distance=-1.8, front=[1, 1, 1], width=500, height=500, img_size=128):
    vis = open3d.visualization.Visualizer()
    vis.create_window(width=width, height=height, visible=False)
    vis.add_geometry(mesh)

    lookat = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    front_array = np.array(front, dtype=np.float32)
    up = np.array([0, 1, 0], dtype=np.float32)
    
    eye = lookat + front_array * camera_distance
    right = np.cross(up, front_array)
    right /= np.linalg.norm(right)
    true_up = np.cross(front_array, right)
    rotation_matrix = np.column_stack((right, true_up, front_array)).T
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation_matrix
    extrinsic[:3, 3] = -rotation_matrix @ eye

    view_control = vis.get_view_control()
    camera_params = view_control.convert_to_pinhole_camera_parameters()
    camera_params.extrinsic = extrinsic
    view_control.convert_from_pinhole_camera_parameters(camera_params)

    vis.poll_events()
    vis.update_renderer()
    image = vis.capture_screen_float_buffer(do_render=True)
    vis.destroy_window()

    image = np.asarray(image)
    image = (image * 255).astype(np.uint8)
    image = skimage.transform.resize(
        image,
        output_shape=(img_size, img_size),
        order=2,
        anti_aliasing=True,
        preserve_range=True).astype(np.uint8)

    return Image.fromarray(image)


class CadRecodeDataset(Dataset):
    def __init__(self, root_dir, split, n_points, normalize_std_pc, noise_scale_pc, img_size,
                normalize_std_img, noise_scale_img, num_imgs, mode, n_samples=None, ext='stl',
                render_backend='pytorch3d', img_cache_dir=None, allow_cache_miss_render=False,
                mesh_latent_cache_dir=None, allow_cache_miss=False,
                depth_cache_dir=None):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.n_samples = n_samples
        self.n_points = n_points  
        self.normalize_std_pc = normalize_std_pc
        self.noise_scale_pc = noise_scale_pc
        self.normalize_std_img = normalize_std_img
        self.noise_scale_img = noise_scale_img
        self.num_imgs = num_imgs
        self.mode = mode
        self.render_backend = render_backend
        self.img_cache_dir = img_cache_dir
        self.allow_cache_miss_render = allow_cache_miss_render
        # Mesh-latent cache escape hatch (distinct from the image-cache one above):
        # when False (default), a partial/incomplete mesh cache must fail-closed.
        self.allow_cache_miss = allow_cache_miss
        self.mesh_latent_cache_dir = mesh_latent_cache_dir
        self.depth_cache_dir = depth_cache_dir
        self._depth_cache = None  # lazy; opened once per process in _get_depth_cache()
        self._mesh_modes = {'mesh', 'pc_img_mesh', 'pc_img_dup', 'pc_img_null', 'pc_img_mesh_joint', 'pc_img_mesh_mix3'}
        self._mesh_latent_index = None
        if self.mode in self._mesh_modes:
            if self.mesh_latent_cache_dir is None:
                raise ValueError(f'mode {self.mode!r} requires mesh_latent_cache_dir')
            # Eager load: avoids DataLoader-worker race and per-call overhead.
            # Control modes also pre-load so forward can read dims if needed.
            if self.mode not in ('pc_img_dup', 'pc_img_null'):
                self._load_mesh_latent_index()
        # fail closed on cache/protocol mismatch (only when the image modality is used)
        if self.img_cache_dir is not None and self.mode != 'pc':
            verify_cache_manifest(self.img_cache_dir, self.render_backend, self.img_size, self.num_imgs)
        if self.split in ['train', 'val']:
            pkl_path = os.path.join(self.root_dir, f'{self.split}.pkl')
            with open(pkl_path, 'rb') as f:
                self.annotations = pickle.load(f)
        else:
            paths = os.listdir(os.path.join(self.root_dir, self.split))
            self.annotations = [
                {'mesh_path': os.path.join(self.split, f)}
                for f in paths if f.endswith('.stl')
            ]

        # Completeness gate: a killed/partial prerender (or a cache reused from another split)
        # leaves missing keys that, fail-closed, would otherwise crash mid-DataLoader hours into a
        # run. Validate the EXPECTED key set up front -- set membership over one listdir, so it is
        # fast AND correct even when stale extra PNGs make the aggregate count look sufficient.
        if (self.img_cache_dir is not None and self.mode != 'pc'
                and not self.allow_cache_miss_render):
            # Only the EFFECTIVE prefix is ever read (__len__/__getitem__ honor n_samples), so a
            # cache rendered for an n_samples subset must not be rejected for unused later examples.
            n_eff = self.n_samples if self.n_samples is not None else len(self.annotations)
            present = {f for f in os.listdir(self.img_cache_dir) if f.endswith('.png')}
            missing = [
                key for key in (
                    a['mesh_path'].rsplit('.', 1)[0].replace('/', '_') + '.png'
                    for a in self.annotations[:n_eff])
                if key not in present
            ]
            if missing:
                raise RuntimeError(
                    f'image cache {self.img_cache_dir!r} is INCOMPLETE: {len(missing)} of '
                    f'{n_eff} expected tiles missing (e.g. {missing[:3]}) -- a killed/partial '
                    f'prerender or a cache from another split. Finish the prerender, or pass '
                    f'allow_cache_miss_render=True. Failing fast before model load.')

        # Mesh-latent cache completeness gate (mirror of the image-cache gate above).
        # The real cache index.json lists ALL keys up front while shards fill non-
        # contiguously, so a key can pass the 'key in index' check yet map to a shard
        # file that has not been written. A partial cache MUST refuse to start training
        # rather than crash mid-run. We verify, over ONE listdir, that (a) every
        # effective key is in the index and (b) every DISTINCT shard those keys
        # reference exists on disk. Control modes (dup/null) read no real latents.
        if (self.mode in self._mesh_modes
                and self.mode not in ('pc_img_dup', 'pc_img_null')
                and not self.allow_cache_miss):
            idx = self._load_mesh_latent_index()
            keymap = idx['keys']
            n_eff = self.n_samples if self.n_samples is not None else len(self.annotations)
            missing_keys = []
            needed_shards = set()
            for a in self.annotations[:n_eff]:
                k = self._key_for(a)
                ref = keymap.get(k)
                if ref is None:
                    missing_keys.append(k)
                else:
                    needed_shards.add(int(ref[0]))
            present_shards = {
                f for f in os.listdir(self.mesh_latent_cache_dir)
                if f.startswith('shard_') and f.endswith('.dat')
            }
            missing_shards = sorted(
                shard_k for shard_k in needed_shards
                if f'shard_{shard_k:05d}.dat' not in present_shards)
            if missing_keys or missing_shards:
                missing_shard_names = [f'shard_{k:05d}.dat' for k in missing_shards[:3]]
                raise RuntimeError(
                    f'mesh_latent_cache {self.mesh_latent_cache_dir!r} is INCOMPLETE: '
                    f'{len(missing_keys)} of {n_eff} expected keys absent from index '
                    f'(e.g. {missing_keys[:3]}); '
                    f'{len(missing_shards)} referenced shard file(s) not yet written '
                    f'(e.g. {missing_shard_names}). The index lists all keys up front '
                    f'while shards fill progressively, so a partial build looks complete '
                    f'by key-membership alone. Finish the cache build, or pass '
                    f'allow_cache_miss=True. Failing fast before model load.')

    def __len__(self):
        return self.n_samples if self.n_samples is not None else len(self.annotations)

    def __getitem__(self, index):
        item = self.annotations[index]

        if self.mode == 'pc':
            input_item = self.get_point_cloud(item)
        elif self.mode == 'img':
            input_item = self.get_img(item)
        elif self.mode == 'pc_img':
            if np.random.rand() < 0.5:
                input_item = self.get_point_cloud(item)
            else:
                input_item = self.get_img(item)
        elif self.mode == 'pc_img_concat':
            pc_item = self.get_point_cloud(item)
            img_item = self.get_img(item)
            input_item = {
                'point_cloud': pc_item['point_cloud'],
                'video': img_item['video'],
                'description': 'Generate cadquery code',
            }
        elif self.mode == 'pc_img_mix3':
            r = np.random.rand()
            if r < 1 / 3:
                input_item = self.get_point_cloud(item)
            elif r < 2 / 3:
                input_item = self.get_img(item)
            else:
                pc_item = self.get_point_cloud(item)
                img_item = self.get_img(item)
                input_item = {
                    'point_cloud': pc_item['point_cloud'],
                    'video': img_item['video'],
                    'description': 'Generate cadquery code',
                }
        elif self.mode == 'mesh':
            input_item = self.get_mesh_latents(item)
        elif self.mode == 'pc_img_mesh':
            pc_item = self.get_point_cloud(item)
            vid_item = self.get_img(item)
            input_item = {
                'point_cloud': pc_item['point_cloud'],
                'video': vid_item['video'],
                'description': 'Generate cadquery code',
                **self._get_real_mesh_latents(item),
            }
        elif self.mode == 'pc_img_dup':
            pc_item = self.get_point_cloud(item)
            vid_item = self.get_img(item)
            input_item = {
                'point_cloud': pc_item['point_cloud'],
                'video': vid_item['video'],
                'description': 'Generate cadquery code',
                'mesh_ctrl': 'dup',
            }
        elif self.mode == 'pc_img_null':
            pc_item = self.get_point_cloud(item)
            vid_item = self.get_img(item)
            input_item = {
                'point_cloud': pc_item['point_cloud'],
                'video': vid_item['video'],
                'description': 'Generate cadquery code',
                'mesh_ctrl': 'null',
            }
        elif self.mode == 'pc_img_mesh_joint':
            # 3-way single-modality joint: pick exactly ONE of {pc, img, mesh} per sample.
            # Schedule: r < 1/3 -> pc; r < 2/3 -> img; r >= 2/3 -> mesh.
            # Mirrors pc_img (2-way joint) extended to three equiprobable branches.
            r = np.random.rand()
            if r < 1 / 3:
                input_item = self.get_point_cloud(item)
            elif r < 2 / 3:
                input_item = self.get_img(item)
            else:
                input_item = self.get_mesh_latents(item)
        elif self.mode == 'pc_img_mesh_mix3':
            # 3-way mix/dropout with concat: mirrors pc_img_mix3 extended to a 4-outcome schedule.
            # r < 1/4 -> pc-only; r < 2/4 -> img-only; r < 3/4 -> mesh-only; r >= 3/4 -> concat all three.
            # Preserves pc_img_mix3's 1/3 single-modality : 1/3 concat ratio (now 3/4 : 1/4),
            # replacing the 2-way joint with a 3-way joint and adding the mesh-only arm.
            r = np.random.rand()
            if r < 1 / 4:
                input_item = self.get_point_cloud(item)
            elif r < 2 / 4:
                input_item = self.get_img(item)
            elif r < 3 / 4:
                input_item = self.get_mesh_latents(item)
            else:
                pc_item = self.get_point_cloud(item)
                vid_item = self.get_img(item)
                input_item = {
                    'point_cloud': pc_item['point_cloud'],
                    'video': vid_item['video'],
                    'description': 'Generate cadquery code',
                    **self._get_real_mesh_latents(item),
                }
        else:
            raise ValueError(f'Invalid mode: {self.mode}')

        input_item['file_name'] = os.path.basename(item['mesh_path'])[:-4]

        if self.split in ['train', 'val']:
            py_path = item['py_path']
            py_path = os.path.join(self.root_dir, py_path)
            with open(py_path, 'r') as f:
                answer = f.read()
            input_item['answer'] = answer

        # Inject per-view depth into the item when the occlusion flag is set AND a depth
        # source exists. Cache path preferred; fall back to get_depth not allowed (would
        # render per-sample in a DataLoader worker, which cannot init CUDA). Fail fast on
        # a missing cache key (mirrors the image-cache fail-fast contract).
        if (os.environ.get('CADRILLE_VIEW_PAINT_OCCLUSION') == '1'
                and 'video' in input_item and 'point_cloud' in input_item):
            if self.depth_cache_dir is not None:
                key = self._key_for(item)
                import numpy as _np
                import torch as _torch
                arr = self._get_depth_cache().get(key)   # (V,H,W) fp16; KeyError if missing
                input_item['depth'] = _torch.from_numpy(arr.astype(_np.float32))  # (V,H,W) float32
            # If depth_cache_dir is None and the flag is set, silently skip (no cache yet;
            # collate will see no 'depth' key and forward will call paint_row without depth,
            # falling back to the coarse in-bounds-only mask as before).

        return input_item

    def _key_for(self, item):
        """Derive the cache key for an annotation item (shared by image and mesh-latent caches)."""
        return item['mesh_path'].rsplit('.', 1)[0].replace('/', '_')

    def _load_mesh_latent_index(self):
        """Load and cache index.json for the mesh latent cache (called once from __init__).
        Uses top-level json import (stdlib, no circular risk).
        """
        if self._mesh_latent_index is None:
            idx_path = os.path.join(self.mesh_latent_cache_dir, 'index.json')
            with open(idx_path) as f:
                self._mesh_latent_index = json.load(f)
        return self._mesh_latent_index

    @staticmethod
    def _mesh_index_dims(idx):
        """Derive (num_latents, dim, np_dtype) from a mesh-latent index dict, tolerant of the
        two field spellings seen in the wild: the dev-tree builder writes 'num_latents', while the
        real cache index uses 'latents'. Accept EITHER; never hardcode. 'dim' is required;
        'dtype' defaults to float16 (extra fields like 'format'/'shard_size' are ignored)."""
        num_latents = idx.get('num_latents')
        if num_latents is None:
            num_latents = idx.get('latents')
        if num_latents is None:
            raise KeyError(
                "mesh_latent_cache index.json is missing the latent-count field: expected "
                "'num_latents' (dev builder) or 'latents' (real cache), found neither.")
        if 'dim' not in idx:
            raise KeyError("mesh_latent_cache index.json is missing required field 'dim'.")
        dim = idx['dim']
        np_dtype = np.dtype(idx.get('dtype', 'float16'))
        return int(num_latents), int(dim), np_dtype

    def _get_real_mesh_latents(self, item):
        """Read one latent from the sharded memmap using the cached index.
        Returns {'mesh_latents': np.ndarray (num_latents, dim) fp16}.
        Fails fast with KeyError for a missing key.
        """
        idx = self._load_mesh_latent_index()
        num_latents, dim, np_dtype = self._mesh_index_dims(idx)
        itemsize = np_dtype.itemsize
        key = self._key_for(item)
        if key not in idx['keys']:
            raise KeyError(
                f'mesh_latent_cache key {key!r} not found in {self.mesh_latent_cache_dir!r}')
        shard_k, row = idx['keys'][key]
        shard_path = os.path.join(self.mesh_latent_cache_dir, f'shard_{shard_k:05d}.dat')
        # Defense-in-depth: the index lists every key up front, but shards fill non-
        # contiguously, so a key can resolve to a shard not yet written. Surface a
        # descriptive error instead of a bare FileNotFoundError from getsize/memmap.
        if not os.path.exists(shard_path):
            raise RuntimeError(
                f'shard {shard_k} for key {key!r} not yet written - mesh cache build '
                f'incomplete (expected {shard_path!r}). The launch-time completeness '
                f'gate should have caught this; pass allow_cache_miss=True only if a '
                f'partial cache is intentional.')
        n_bytes = os.path.getsize(shard_path)
        n_rows = n_bytes // (num_latents * dim * itemsize)
        mm = np.memmap(shard_path, dtype=np_dtype, mode='r', shape=(n_rows, num_latents, dim))
        return {'mesh_latents': np.array(mm[row])}  # copy out -> writable

    def get_mesh_latents(self, item):
        """Public entry point for mesh-only mode.
        Returns {'mesh_latents': np.ndarray (num_latents, dim) fp16, 'description': str}.
        """
        latent_dict = self._get_real_mesh_latents(item)
        return {'description': 'Generate cadquery code', **latent_dict}


    def get_img(self, item):
        if self.img_cache_dir is not None:
            key = item['mesh_path'].rsplit('.', 1)[0].replace('/', '_')
            cache_path = os.path.join(self.img_cache_dir, key + '.png')
            if os.path.exists(cache_path):
                return {'video': [Image.open(cache_path).convert('RGB')],
                        'description': 'Generate cadquery code'}
            if not self.allow_cache_miss_render:
                raise RuntimeError(
                    f'image cache miss for {key!r} in {self.img_cache_dir!r} '
                    f'(allow_cache_miss_render=False): refusing to live-render a missing tile, which '
                    f'would mix protocols. Complete the prerender, or pass allow_cache_miss_render=True.')
        vertices, faces = self._render_frame_mesh(item)
        fronts = [[1, 1, 1], [-1, -1, -1], [-1, 1, -1], [1, -1, 1]]

        if self.render_backend == 'pytorch3d':
            from render_p3d import render_views
            arrs = render_views(vertices, faces, fronts, camera_distance=-0.9, img_size=self.img_size,
                                supersample_size=self.img_size * 500 // 128)
            images = [Image.fromarray(a) for a in arrs]
        else:
            o3d_mesh = open3d.geometry.TriangleMesh()
            o3d_mesh.vertices = open3d.utility.Vector3dVector(vertices)
            o3d_mesh.triangles = open3d.utility.Vector3iVector(faces)
            o3d_mesh.paint_uniform_color(np.array([255, 255, 136]) / 255.0)
            o3d_mesh.compute_vertex_normals()
            images = [mesh_to_image(o3d_mesh, camera_distance=-0.9, front=front, img_size=self.img_size)
                      for front in fronts]
                
        images = [ImageOps.expand(image, border=3, fill='black') for image in images]
        if self.num_imgs == 1:
            images = [images[0]]
        elif self.num_imgs == 2:
            images = [Image.fromarray(np.hstack((
                np.array(images[0]), np.array(images[1])
            )))]
        elif self.num_imgs == 4:
            images = [Image.fromarray(np.vstack((
                np.hstack((np.array(images[0]), np.array(images[1]))),
                np.hstack((np.array(images[2]), np.array(images[3])))
            )))]
        else:
            raise ValueError(f'Invalid number of images: {self.num_imgs}')

        input_item = {
            'video': images,
            'description': 'Generate cadquery code'
        }
        return input_item

    def _render_frame_mesh(self, item):
        """Load item's mesh into the RENDER frame and return (vertices, faces).

        For train/val this is the [0,1] image cube: raw / normalize_std_img + 0.5 -- the
        EXACT transform get_img renders in. The B2a painter maps points to the same cube
        (pts_img = points_pc * pc_to_img_scale + 0.5), so a depth buffer rendered from
        these verts (get_depth) lands in the painter's frame. Sharing this one method is
        what keeps the depth cache and the RGB cache in the same frame BY CONSTRUCTION;
        rendering the raw STL instead (~+-100 units) silently breaks the visibility test.
        For the test split get_point_cloud uses a different convention, so depth-based
        view-painting is train/val only.
        """
        mesh = trimesh.load(os.path.join(self.root_dir, item['mesh_path']))
        if self.split in ['train', 'val']:
            mesh.apply_transform(trimesh.transformations.scale_matrix(1 / self.normalize_std_img))
            mesh.apply_transform(trimesh.transformations.translation_matrix([0.5, 0.5, 0.5]))
        return np.asarray(mesh.vertices), np.asarray(mesh.faces)

    def _get_depth_cache(self):
        """Lazy-open the DepthCache once per process (fork-safe: opened after fork)."""
        if self._depth_cache is None:
            from mesh_depth_cache import DepthCache
            self._depth_cache = DepthCache(self.depth_cache_dir)
        return self._depth_cache

    def get_depth(self, item):
        """Per-view occlusion-correct mesh depth (V, img_size, img_size) float32, +inf at
        background, in the SAME frame as get_img. This is the frame-owning entry point the
        depth-cache builder wires through mesh_depth_cache.build_depth_cache (dataloader
        workers consume the prebuilt cache; they cannot render). camera_distance=-0.9 and
        the 4 fronts match get_img's render_views call exactly."""
        from render_p3d import render_depth
        vertices, faces = self._render_frame_mesh(item)
        fronts = [[1, 1, 1], [-1, -1, -1], [-1, 1, -1], [1, -1, 1]]
        return render_depth(vertices, faces, fronts, camera_distance=-0.9, img_size=self.img_size)

    def get_point_cloud(self, item):
        mesh = trimesh.load(os.path.join(self.root_dir, item['mesh_path']))
        mesh = self._augment_pc(mesh)
        feature_set = _pc_feature_set()
        point_cloud = mesh_to_point_cloud(mesh, self.n_points, feature_set=feature_set)

        if self.split in ['train', 'val']:
            point_cloud[:, :3] = point_cloud[:, :3] / self.normalize_std_pc
        else:
            point_cloud[:, :3] = (point_cloud[:, :3] - 0.5) * 2

        input_item = {
            'point_cloud': point_cloud,
            'description': 'Generate cadquery code',
        }
        return input_item

    def _augment_pc(self, mesh):
        if self.noise_scale_pc is not None and np.random.rand() < 0.5:
            mesh.vertices += np.random.normal(loc=0, scale=self.noise_scale_pc, size=mesh.vertices.shape)
        return mesh


class Text2CADDataset(Dataset):
    def __init__(self, root_dir, split, code_dir='cadquery', n_samples=None):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.n_samples = n_samples
        self.code_dir = code_dir
        pkl_path = os.path.join(self.root_dir, f'{self.split}.pkl')
        with open(pkl_path, 'rb') as f:
            self.annotations = pickle.load(f)

    def __len__(self):
        return self.n_samples if self.n_samples is not None else len(self.annotations)

    def __getitem__(self, index):
        item = self.annotations[index]

        input_item = {
            'description': item['description'],
            'file_name': item['uid']
        }

        if self.split in ['train', 'val']:
            py_path = f'{item["uid"]}.py'
            py_path = os.path.join(self.root_dir, self.code_dir, py_path)
            with open(py_path, 'r') as f:
                answer = f.read()
            input_item['answer'] = answer
        return input_item
