import os
from functools import partial
from argparse import ArgumentParser

# This is the eval CLI (`python test.py ...`), not a unittest module, but it matches unittest's
# default `test*.py` discovery pattern. Guard the heavy runtime deps so `python -m unittest discover`
# can import it (it defines no TestCase, so discovery then skips it) without the training stack
# installed. A real run still surfaces a missing dep -- the except re-raises under __main__.
try:
    import torch
    from tqdm import tqdm
    from transformers import AutoProcessor
    from torch.utils.data import DataLoader, ConcatDataset

    from cadrille import Cadrille, collate, _pc_feature_set, _PC_N_EXTRA
    from dataset import Text2CADDataset, CadRecodeDataset
except ImportError:
    if __name__ == '__main__':
        raise


def _checkpoint_has_view_paint(checkpoint_path):
    """Best-effort: does the checkpoint hold view_paint.* weights? Used to refuse a silent
    drop of a trained B2a head when --view-paint is not set (from_pretrained would discard
    those keys with only a warning). Returns False for a hub id we can't cheaply inspect."""
    import glob
    import json
    import struct
    if not os.path.isdir(checkpoint_path):
        return False
    idx = os.path.join(checkpoint_path, 'model.safetensors.index.json')
    if os.path.exists(idx):
        try:
            with open(idx) as f:
                return any(k.startswith('view_paint') for k in json.load(f).get('weight_map', {}))
        except Exception:
            return False
    for st in glob.glob(os.path.join(checkpoint_path, '*.safetensors')):
        try:
            with open(st, 'rb') as f:
                header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
            if any(k.startswith('view_paint') for k in header):
                return True
        except Exception:
            pass
    return False


def _checkpoint_pc_extra_dim(checkpoint_path):
    """The n_extra (= point_encoder.projection.in_features - 51) baked into the checkpoint by
    CADRILLE_PC_FEATURES at train time, or None for a hub id / shape we can't cheaply inspect.
    Used to refuse a silent train/eval flag mismatch: from_pretrained drops a size-mismatched
    point_encoder.projection with only a warning, leaving it random-init -> garbage metrics."""
    import glob
    import json
    import struct
    if not os.path.isdir(checkpoint_path):
        return None
    key = 'point_encoder.projection.weight'

    def _in_features(header):
        meta = header.get(key)
        if isinstance(meta, dict) and len(meta.get('shape', [])) == 2:
            return meta['shape'][1]   # [out_features, in_features]
        return None

    files = []
    idx = os.path.join(checkpoint_path, 'model.safetensors.index.json')
    if os.path.exists(idx):
        try:
            with open(idx) as f:
                wm = json.load(f).get('weight_map', {})
            if key in wm:
                files = [os.path.join(checkpoint_path, wm[key])]
        except Exception:
            return None
    if not files:
        files = sorted(glob.glob(os.path.join(checkpoint_path, '*.safetensors')))
    for st in files:
        try:
            with open(st, 'rb') as f:
                header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
            inf = _in_features(header)
            if inf is not None:
                return inf - 51
        except Exception:
            pass
    return None


def run(data_path, split, mode, checkpoint_path, py_path, num_workers,
        img_cache_dir=None, img_size=128, n_points=256, allow_cache_miss_render=False,
        view_paint=False, n_samples=1, temperature=1.0, top_p=0.95, limit=0):
    # should be no predicted codes from previous experiments
    os.makedirs(py_path, exist_ok=True)
    assert len(os.listdir(py_path)) == 0

    # B2a view-painting is gated in Cadrille.__init__ on these env vars, so set them BEFORE
    # from_pretrained. Train and eval must agree: a head trained with B2a evaluated without
    # it (or vice versa) silently mismatches the forward path.
    if view_paint:
        # The painting head only fires on rows that carry BOTH a point cloud and an image
        # (cadrille.py: paint_on needs (is_pc & is_img).any()), which only the concat / mix3 modes
        # produce. Guard the other direction of the train/eval mismatch: --view-paint with a mode
        # that yields no pc+img row would build+assert the head yet silently evaluate the baseline.
        if mode not in ('pc_img_concat', 'pc_img_mix3'):
            raise RuntimeError(
                f'--view-paint needs a mode whose samples carry both point-cloud and image so the '
                f'painting head actually fires (pc_img_concat or pc_img_mix3); got --mode {mode}, '
                f'which would build the head but evaluate the baseline path with a B2a checkpoint.')
        os.environ['CADRILLE_VIEW_PAINT'] = '1'
        os.environ['CADRILLE_IMG_SIZE'] = str(img_size)
    elif _checkpoint_has_view_paint(checkpoint_path):
        raise RuntimeError(
            f'{checkpoint_path} contains view_paint.* weights but --view-paint was not set; '
            f'from_pretrained would silently DROP the trained painting head and evaluate the '
            f'baseline path. Re-run with --view-paint --img-size <training img_size>.')

    # pc-feature width contract: CADRILLE_PC_FEATURES bakes point_encoder.projection's width at
    # train time. Cadrille.__init__ rebuilds that width from the SAME env at eval, so a forgotten
    # or wrong flag makes from_pretrained silently drop the size-mismatched projection (random
    # init -> garbage metrics, no crash). Compare the checkpoint's stored width to the eval flag.
    want_extra = _PC_N_EXTRA[_pc_feature_set()]
    ckpt_extra = _checkpoint_pc_extra_dim(checkpoint_path)
    if ckpt_extra is not None and ckpt_extra != want_extra:
        raise RuntimeError(
            f'point_encoder width mismatch: {checkpoint_path} was trained with n_extra={ckpt_extra} '
            f'(pc dim {3 + ckpt_extra}) but eval has CADRILLE_PC_FEATURES={_pc_feature_set()!r} '
            f'(n_extra={want_extra}). Set the SAME flag used at training, else from_pretrained '
            f'silently random-inits point_encoder.projection and the metrics are meaningless.')

    model = Cadrille.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',
        device_map='auto')
    if view_paint:
        assert model.view_paint is not None, (
            'view_paint requested but Cadrille built no head; check CADRILLE_VIEW_PAINT gating.')

    processor = AutoProcessor.from_pretrained(
        'Qwen/Qwen2-VL-2B-Instruct', 
        min_pixels=256 * 28 * 28, 
        max_pixels=1280 * 28 * 28,
        padding_side='left')

    if mode == 'text':
        dataset = Text2CADDataset(
            root_dir=os.path.join(data_path, 'text2cad'),
            split='test')
        batch_size = 32
    else:  # mode in ('pc', 'img')
        dataset = CadRecodeDataset(
            root_dir=data_path,
            split=split,
            n_points=n_points,
            normalize_std_pc=100,
            noise_scale_pc=None,
            img_size=img_size,
            normalize_std_img=200,
            noise_scale_img=-1,
            num_imgs=4,
            mode=mode,
            img_cache_dir=img_cache_dir,
            allow_cache_miss_render=allow_cache_miss_render)
        batch_size = 256 if mode == 'pc' else 32

    # Scale the eval batch down for high-capacity configs so inference does not OOM on an 80GB GPU.
    # pc prefill cost ~ batch * prompt_len * vocab (lm_head); 1024 point tokens give a ~1100-token
    # prompt, so batch 256 needs ~75GB. Image/concat cost ~ batch * (img_size)^2 visual attention;
    # 256px renders need ~63GB at batch 32. The default 256pt/128px path is unchanged.
    if n_points >= 1024:
        batch_size = min(batch_size, 64)
    if img_size >= 256 and mode != 'pc':
        batch_size = min(batch_size, 8)

    # --limit: restrict the base dataset to the first `limit` items before tiling N times.
    # The ConcatDataset([dataset] * n_samples) tiling and counter // len(dataset) naming
    # both reference `dataset` after this optional truncation, so the sample-index arithmetic
    # stays correct regardless of limit.
    if limit > 0:
        from torch.utils.data import Subset
        dataset = Subset(dataset, range(min(limit, len(dataset))))

    counter = 0
    # img live-render must not run inside forked workers: render_p3d falls back to CPU in a
    # worker (CUDA-in-fork crash), which is both glacially slow AND not bit-identical to the
    # GPU-rasterized cache. So workers are safe only for pc, or for img with a cache that is
    # purely a PNG read -- NOT when --allow-cache-miss-render could trigger a live render.
    cache_is_read_only = img_cache_dir is not None and not allow_cache_miss_render
    eff_workers = num_workers if (mode == 'pc' or cache_is_read_only) else 0
    dataloader = DataLoader(
        dataset=ConcatDataset([dataset] * n_samples),
        batch_size=batch_size,
        num_workers=eff_workers,
        collate_fn=partial(collate, processor=processor, n_points=n_points, eval=True))

    for batch in tqdm(dataloader):
        # Greedy (n_samples==1, default): keep the call exactly as-is so the deterministic
        # baseline is byte-identical to before. Sampling (n_samples>1): enable do_sample so
        # each of the N copies decodes to a different program.
        generate_kwargs = dict(
            input_ids=batch['input_ids'].to(model.device),
            attention_mask=batch['attention_mask'].to(model.device),
            point_clouds=batch['point_clouds'].to(model.device),
            is_pc=batch['is_pc'].to(model.device),
            is_img=batch['is_img'].to(model.device),
            pixel_values_videos=batch['pixel_values_videos'].to(model.device) if batch.get('pixel_values_videos', None) is not None else None,
            video_grid_thw=batch['video_grid_thw'].to(model.device) if batch.get('video_grid_thw', None) is not None else None,
            max_new_tokens=768)
        if n_samples > 1:
            generate_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        generated_ids = model.generate(**generate_kwargs)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(batch.input_ids, generated_ids)
        ]
        py_strings = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        for stem, py_string in zip(batch['file_name'], py_strings):
            file_name = f'{stem}+{counter // len(dataset)}.py'
            with open(os.path.join(py_path, file_name), 'w') as f:
                f.write(py_string)
            counter += 1


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--data-path', type=str, default='./data')
    parser.add_argument('--split', type=str, default='deepcad_test_mesh')
    parser.add_argument('--mode', type=str, default='pc')
    parser.add_argument('--checkpoint-path', type=str, default='maksimko123/cadrille')
    parser.add_argument('--py-path', type=str, default='./work_dirs/tmp_py')
    parser.add_argument('--num-workers', type=int, default=16)
    parser.add_argument('--img-cache-dir', type=str, default=None)
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--n-points', type=int, default=256)
    parser.add_argument('--allow-cache-miss-render', action='store_true',
                        help='permit live-rendering tiles missing from --img-cache-dir (default: fail closed)')
    parser.add_argument('--view-paint', action='store_true',
                        help='evaluate a B2a-trained checkpoint: enables the gated view-painting '
                             'head (must match training; --img-size must equal the training render size)')
    parser.add_argument('--n-samples', type=int, default=1,
                        help='number of samples per mesh (default 1 = greedy; >1 enables do_sample)')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='sampling temperature (only used when --n-samples > 1)')
    parser.add_argument('--top-p', type=float, default=0.95,
                        help='nucleus sampling top-p (only used when --n-samples > 1)')
    parser.add_argument('--limit', type=int, default=0,
                        help='cap the base dataset to the first N meshes before tiling (0 = no limit)')
    args = parser.parse_args()
    run(args.data_path, args.split, args.mode, args.checkpoint_path, args.py_path,
        args.num_workers, args.img_cache_dir, args.img_size, args.n_points,
        args.allow_cache_miss_render, args.view_paint,
        args.n_samples, args.temperature, args.top_p, args.limit)
