import os
import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from qwen_vl_utils import process_vision_info
from transformers import Qwen2VLForConditionalGeneration
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLCausalLMOutputWithPast


# CADRILLE_PC_FEATURES selects which mesh-derived per-point channels augment the xyz pc:
#   unset / '0'   -> 'off'        : xyz only             (N x 3)
#   '1' / 'both'  -> 'both'       : + normals[3] + curv  (N x 7)   ['1' kept for back-compat]
#   'normals'     -> 'normals'    : + normals[3]         (N x 6)
#   'curvature'   -> 'curvature'  : + curvature[1]       (N x 4)
_PC_N_EXTRA = {'off': 0, 'normals': 3, 'curvature': 1, 'both': 4, 'rich': 6}


def _pc_feature_set():
    # Fail closed on unrecognized values: the flag is hand-typed and drives multi-hour runs,
    # so a typo ('normal', 'curv', ...) must NOT silently fall through to the plain-pc baseline.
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


def _pc_feature_dim():
    return 3 + _PC_N_EXTRA[_pc_feature_set()]


def _georope_enabled():
    return os.environ.get('CADRILLE_GEOROPE') == '1'


def quantize_xyz_to_bins(xyz, n_bins=64):
    # Per-sample min-max each axis to [0, n_bins-1]. Robust to the train (/std) vs
    # test ((x-0.5)*2) normalization conventions, since we rescale per point cloud.
    lo = xyz.amin(dim=0, keepdim=True)
    hi = xyz.amax(dim=0, keepdim=True)
    norm = (xyz - lo) / (hi - lo + 1e-6)
    return torch.clamp((norm * (n_bins - 1)).round().long(), 0, n_bins - 1)


def _apply_georope(position_ids, rope_deltas, attention_mask, point_clouds, is_pc, n_bins=64):
    # position_ids: (3, B, S) from the stock get_rope_index. point_clouds: (B, N, D).
    # For each is_pc row, overwrite the 256 pc-token slots' (t,h,w) IDs with quantized
    # xyz bins (blocker #2: slots found positionally via attention_mask, gated on is_pc,
    # never id==pad), then recompute rope_deltas as max_pos + 1 - attention_mask.shape[1]
    # (blocker #1: full padded length S, the stock convention, so batched left-padded
    # decode stays correct).
    position_ids = position_ids.clone()
    rope_deltas = rope_deltas.clone()
    n_points = point_clouds.shape[1]
    for i in range(position_ids.shape[1]):
        if not bool(is_pc[i]):
            continue
        start = int(attention_mask.shape[1] - attention_mask[i].sum())  # first real token (left-pad)
        sl = slice(start, start + n_points)
        bins = quantize_xyz_to_bins(point_clouds[i, :, :3], n_bins)  # (N, 3) long, 0..n_bins-1
        position_ids[0, i, sl] = bins[:, 0].to(position_ids.device)
        position_ids[1, i, sl] = bins[:, 1].to(position_ids.device)
        position_ids[2, i, sl] = bins[:, 2].to(position_ids.device)
        real = attention_mask[i].bool()
        max_pos = int(position_ids[:, i, real].max())
        rope_deltas[i, 0] = max_pos + 1 - attention_mask.shape[1]  # stock convention: full padded length S, not n_attended
    return position_ids, rope_deltas


def collate(batch, processor, n_points, eval=False):
    messages = []
    is_pc = [0] * len(batch)
    is_img = [0] * len(batch)
    is_mesh = [0] * len(batch)
    if not eval:
        for i, m in enumerate(batch):
            if 'point_cloud' in m.keys():
                is_pc[i] = 1
            if ('mesh_latents' in m) or ('mesh_ctrl' in m):
                is_mesh[i] = 1
            if 'video' in m.keys():
                is_img[i] = 1
                user_content = [
                    {'type': 'video', 'video': m['video'], 'fps': 1.0},
                    {'type': 'text', 'text': m['description']}
                ]
            else:
                user_content = [
                    {'type': 'text', 'text': m['description']}
                ]
            message = [{
                    'role': 'user',
                    'content': user_content
                },
                {
                    'role': 'assistant',
                    'content': [
                        {'type': 'text', 'text': m['answer']}
                    ]
                }]
            messages.append(message)
        texts = [
            processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=False) 
            for msg in messages] 
    else:
        for i, m in enumerate(batch):
            if 'point_cloud' in m.keys():
                is_pc[i] = 1
            if ('mesh_latents' in m) or ('mesh_ctrl' in m):
                is_mesh[i] = 1
            if 'video' in m.keys():
                is_img[i] = 1
                user_content = [
                    {'type': 'video', 'video': m['video'], 'fps': 1.0},
                    {'type': 'text', 'text': m['description']}
                ]
            else:
                user_content = [
                    {'type': 'text', 'text': m['description']}
                ]
            messages.append([{
                    'role': 'user',
                    'content': user_content
                }])
        texts = [
            processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) 
            for msg in messages]


    # L2 mesh block sizing: the BLOCK token count must equal the latent count, and the
    # placeholder/proj in-dim must equal the latent dim. Derive both from the data (never
    # hardcode 256/512) so a future rebuilt/eval cache at a different count/dim is handled.
    # Rows carrying real `mesh_latents` define (num_latents, dim); FAIL LOUD if they disagree.
    mesh_num_latents = None
    mesh_dim = None
    for m in batch:
        if 'mesh_latents' in m:
            shp = tuple(getattr(m['mesh_latents'], 'shape', ()))  # ndarray/tensor
            if len(shp) < 2:
                raise ValueError(
                    f"mesh_latents must be 2-D (num_latents, dim); got shape {shp}")
            nl, d = int(shp[-2]), int(shp[-1])
            if mesh_num_latents is None:
                mesh_num_latents, mesh_dim = nl, d
            elif (nl, d) != (mesh_num_latents, mesh_dim):
                raise ValueError(
                    "inconsistent mesh_latents shapes within a batch: "
                    f"({mesh_num_latents},{mesh_dim}) vs ({nl},{d})")
    # dup/null control rows carry no real latents but still occupy a mesh block of the same
    # token count as the real latents. When the batch has NO real latents to derive from,
    # fall back to the configured latent count (CADRILLE_MESH_NUM_LATENTS, default 256 to
    # match the current cache). The matched-budget dup contract (block == pc block) is
    # enforced in the graft, which asserts n_points == num_latents there.
    if mesh_num_latents is None:
        mesh_num_latents = int(os.environ.get('CADRILLE_MESH_NUM_LATENTS', '256'))
    # The collated mesh BLOCK token count must equal the latent (token) count.
    assert mesh_num_latents > 0, f"mesh_num_latents must be positive, got {mesh_num_latents}"

    points_inputs = ''.join(n_points * [processor.tokenizer.pad_token])
    mesh_inputs = ''.join(mesh_num_latents * [processor.tokenizer.pad_token])

    for i in range(len(texts)):
        prefix = (points_inputs if is_pc[i] else '') + (mesh_inputs if is_mesh[i] else '')
        texts[i] = prefix + texts[i]

    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors='pt')

    inputs['point_clouds'] = torch.stack([
        torch.tensor(m['point_cloud']) if is_pc[i] else torch.zeros(n_points, _pc_feature_dim())
        for i, m in enumerate(batch)])
    # Depth: only added when CADRILLE_VIEW_PAINT_OCCLUSION=1 AND at least one item carries
    # a 'depth' tensor (dataset.__getitem__ injects it). When off, nothing is added, so the
    # batch dict is byte-identical to the pre-depth build (flag-off byte-identity contract).
    if os.environ.get('CADRILLE_VIEW_PAINT_OCCLUSION') == '1' and any('depth' in m for m in batch):
        _depth_none_shape = None
        for m in batch:
            if 'depth' in m:
                _depth_none_shape = m['depth'].shape   # (V,H,W)
                break
        inputs['depth'] = torch.stack([
            m['depth'] if 'depth' in m else torch.zeros(_depth_none_shape)
            for m in batch])  # (B,V,H,W) float32
    inputs['is_pc'] = torch.tensor(is_pc, dtype=torch.bool)
    inputs['is_img'] = torch.tensor(is_img, dtype=torch.bool)
    inputs['is_mesh'] = torch.tensor(is_mesh, dtype=torch.bool)
    # Placeholder for rows with no real latents (dup/null, or non-mesh rows) tracks the
    # derived (num_latents, dim) so the stacked tensor is uniform; the graft never reads
    # these placeholder values for dup/null rows. When no real latents exist in the batch
    # the dim is unknown here (collate has no model handle) -> fall back to CADRILLE_MESH_DIM.
    _mesh_pad_dim = mesh_dim if mesh_dim is not None else int(os.environ.get('CADRILLE_MESH_DIM', '512'))
    inputs['mesh_latents'] = torch.stack([
        torch.tensor(m['mesh_latents'], dtype=torch.float32) if 'mesh_latents' in m
        else torch.zeros(mesh_num_latents, _mesh_pad_dim)
        for m in batch])
    # FAIL LOUD: the collated mesh-block token count MUST equal num_latents (so the pad-token
    # prefix block and the latent tensor stay in lockstep; a future cache at a different count
    # crashes here, not silently).
    assert inputs['mesh_latents'].shape[1] == mesh_num_latents, (
        f"collated mesh block count ({inputs['mesh_latents'].shape[1]}) != num_latents "
        f"({mesh_num_latents}); mesh pad block and latent tensor are out of sync.")
    inputs['mesh_ctrl_code'] = torch.tensor(
        [1 if m.get('mesh_ctrl') == 'dup' else 2 if m.get('mesh_ctrl') == 'null' else 0
         for m in batch], dtype=torch.long)

    if 'pixel_values_videos' in inputs.keys():
        pixel_values_videos = inputs['pixel_values_videos'].new_zeros((
            len(batch), torch.prod(inputs['video_grid_thw'][0]),
            inputs['pixel_values_videos'].shape[1]))
        pixel_values_videos[inputs['is_img']] = torch.stack(
            torch.chunk(inputs['pixel_values_videos'], 
            chunks=sum(inputs['is_img'])))
        inputs['pixel_values_videos'] = pixel_values_videos
    
        video_grid_thw = inputs['video_grid_thw'].new_zeros((len(batch), 3))
        video_grid_thw[inputs['is_img']] = inputs['video_grid_thw']
        inputs['video_grid_thw'] = video_grid_thw

    if not eval:
        input_ids_lists = inputs['input_ids'].tolist()
        assert len(messages) == len(input_ids_lists)

        labels_list = []
        for ids_list in input_ids_lists:
            label_ids = [-100] * len(ids_list)
            for begin_end_indexs in find_assistant_content_sublist_indexes(ids_list):
                label_ids[begin_end_indexs[0] + 2: begin_end_indexs[1] + 1] = \
                    ids_list[begin_end_indexs[0] + 2: begin_end_indexs[1] + 1]
            labels_list.append(label_ids)
        labels_ids = torch.tensor(labels_list, dtype=torch.int64)
        inputs['labels'] = labels_ids
    else:
        inputs['file_name'] = [m['file_name'] for m in batch]
    return inputs


def find_assistant_content_sublist_indexes(l):
    start_indexes = []
    end_indexes = []

    # Iterate through the list to find starting points
    for i in range(len(l) - 1):
        # Check if the current and next element form the start sequence
        if l[i] == 151644 and l[i + 1] == 77091:
            start_indexes.append(i)
            # Now look for the first 151645 after the start
            for j in range(i + 2, len(l)):
                if l[j] == 151645:
                    end_indexes.append(j)
                    break  # Move to the next start after finding the end

    return list(zip(start_indexes, end_indexes))


class FourierEmbedder(nn.Module):
    def __init__(self,
                 num_freqs=6,
                 logspace=True,
                 include_input=True,
                 include_pi=True):
        super().__init__()

        if logspace:
            frequencies = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        else:
            frequencies = torch.linspace(
                1.0,
                2.0 ** (num_freqs - 1),
                num_freqs,
                dtype=torch.float32)

        if include_pi:
            frequencies *= torch.pi

        self.register_buffer('frequencies', frequencies, persistent=False)
        self.include_input = include_input

    def forward(self, x):
        embed = (x[..., None].contiguous() * self.frequencies).view(*x.shape[:-1], -1)
        if self.include_input:
            return torch.cat((x, embed.sin(), embed.cos()), dim=-1)
        else:
            return torch.cat((embed.sin(), embed.cos()), dim=-1)


class FourierPointEncoder(nn.Module):
    def __init__(self, hidden_size, n_extra=0):
        super().__init__()
        self.fourier_embedder = FourierEmbedder(num_freqs=8, include_pi=False)
        self.n_extra = n_extra
        self.projection = nn.Linear(51 + n_extra, hidden_size)

    def forward(self, points):
        x = self.fourier_embedder(points[..., :3])
        if self.n_extra:
            x = torch.cat([x, points[..., 3:3 + self.n_extra]], dim=-1)
        return self.projection(x)
    

class Cadrille(Qwen2VLForConditionalGeneration):    
    def __init__(self, config):
        super().__init__(config)
     
        torch.set_default_dtype(torch.float32)
        n_extra = _PC_N_EXTRA[_pc_feature_set()]
        self.point_encoder = FourierPointEncoder(config.hidden_size, n_extra=n_extra)
        # B2a gated view-painting: opt-in via env so baselines are byte-unchanged.
        self.view_paint = None
        if os.environ.get('CADRILLE_VIEW_PAINT') == '1':
            from b2a_paint import ViewPaintHead
            self.view_paint = ViewPaintHead(
                hidden_size=config.hidden_size,
                img_size=int(os.environ.get('CADRILLE_IMG_SIZE', '128')),  # match the training img_size; set explicitly for 256px runs
                merge_size=config.vision_config.spatial_merge_size)
        # L2 gated mesh modality: opt-in via env so all existing modes are byte-unchanged.
        self.mesh_modality = os.environ.get('CADRILLE_MESH') == '1'
        if self.mesh_modality:
            from mesh_tokenizer.encoder import MeshProjection
            mesh_dim = int(os.environ.get('CADRILLE_MESH_DIM', '512'))
            self.mesh_proj = MeshProjection(mesh_dim, config.hidden_size)
            self.mesh_alpha = nn.Parameter(torch.zeros(1))
        torch.set_default_dtype(torch.bfloat16)

    def get_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None,
                       attention_mask=None, point_clouds=None, is_pc=None):
        position_ids, rope_deltas = super().get_rope_index(
            input_ids, image_grid_thw, video_grid_thw, attention_mask)
        if (_georope_enabled() and is_pc is not None and point_clouds is not None
                and bool(is_pc.any())):
            am = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
            position_ids, rope_deltas = _apply_georope(
                position_ids, rope_deltas, am, point_clouds, is_pc, n_bins=64)
        return position_ids, rope_deltas

    def _mesh_grafted_embeds(self, inputs_embeds, mesh_latents, is_mesh, attention_mask,
                             is_pc, n_points, mesh_ctrl_code=None):
        """Graft mesh projections into the pre-allocated mesh-token block.

        Position: [pc-block (n_points tokens if is_pc)] [mesh-block (num_latents tokens)] [chat].
        ctrl codes: 0=real (tanh(alpha)*mesh_proj output), 1=dup (copy of this row's pc embeds),
                    2=null (zeros). Gate tanh(alpha) is always computed so gradients flow from
                    step 0: at init alpha=0 the real block is zero-valued but alpha still receives
                    d/d_alpha tanh(0)=1 gradient. Do NOT early-return on gate==0 (kills learning).

        Block size is DERIVED from the collated mesh_latents tensor (shape (B, num_latents, dim)),
        never hardcoded. FAIL LOUD if the latent dim does not match the mesh_proj in_features, so a
        future rebuilt/eval cache at a different count/dim crashes here rather than silently.
        """
        if not self.mesh_modality or is_mesh is None or not bool(is_mesh.any()):
            return inputs_embeds
        # Derive the mesh-block token count and dim from the data (collate guarantees
        # mesh_latents is (B, num_latents, dim) for every row, real or placeholder).
        mesh_num_latents = int(mesh_latents.shape[-2])
        mesh_dim = int(mesh_latents.shape[-1])
        proj_in = int(self.mesh_proj.proj.in_features)
        assert mesh_dim == proj_in, (
            f"mesh_latents last dim ({mesh_dim}) must equal mesh_proj in_features ({proj_in}); "
            "cache dim and CADRILLE_MESH_DIM/checkpoint disagree (rebuild cache or fix dim).")
        start_idxs = attention_mask.shape[1] - attention_mask.sum(axis=1)
        # proj computed per-row (only for is_mesh rows) in fp32 - mirrors point_encoder pattern:
        # fp32 weights + fp32 input, cast output to embeds dtype. No wasted compute on non-mesh rows.
        for i in range(inputs_embeds.shape[0]):
            if not bool(is_mesh[i]):
                continue
            mesh_start = int(start_idxs[i]) + (n_points if (is_pc is not None and bool(is_pc[i])) else 0)
            code = int(mesh_ctrl_code[i]) if mesh_ctrl_code is not None else 0
            if code == 1:
                # dup: .detach().clone() is intentional - dup is a non-trainable capacity
                # control; no gradient should flow back to the pc encoder from this block.
                # Matched-budget control: the dup block (= num_latents tokens) must equal the
                # pc budget so it copies exactly the pc block.
                if n_points != mesh_num_latents:
                    raise ValueError(
                        "mesh ctrl dup requires n_points == mesh num_latents (matched-budget "
                        f"control), got n_points={n_points}, num_latents={mesh_num_latents}")
                if is_pc is None or not bool(is_pc[i]):
                    raise ValueError(f"mesh ctrl dup at row {i} but is_pc[i] is False")
                pc_start = int(start_idxs[i])
                block = inputs_embeds[i, pc_start:pc_start + mesh_num_latents, :].detach().clone()
            elif code == 2:
                # null: zero block (zeros * anything = zeros; gate not needed here).
                block = torch.zeros(mesh_num_latents, inputs_embeds.shape[-1],
                                    dtype=inputs_embeds.dtype, device=inputs_embeds.device)
            else:
                # real (code==0): project in fp32 (mesh_proj weights are fp32), cast result.
                block = (torch.tanh(self.mesh_alpha.float()) * self.mesh_proj(mesh_latents[i].float())).to(inputs_embeds.dtype)
            inputs_embeds[i, mesh_start:mesh_start + mesh_num_latents, :] = block.contiguous()
        return inputs_embeds

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        rope_deltas=None,
        cache_position=None,
        point_clouds=None,
        is_pc=None,
        is_img=None,
        mesh_latents=None,
        is_mesh=None,
        mesh_ctrl_code=None,
        depth=None):

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
            if pixel_values is not None:
                pixel_values = pixel_values.type(self.visual.get_dtype())
                image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
                n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                n_image_features = image_embeds.shape[0]
                if n_image_tokens != n_image_features:
                    raise ValueError(
                        f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                    )
                image_mask = (
                    (input_ids == self.config.image_token_id)
                    .unsqueeze(-1)
                    .expand_as(inputs_embeds)
                    .to(inputs_embeds.device)
                )
                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            video_embeds = None
            vgt_full = None
            if is_img is not None and is_img.sum() > 0 and pixel_values_videos is not None:
                vgt_full = video_grid_thw  # B2a fix 1: capture per-row grid BEFORE the [is_img] filter
                pixel_values_videos = pixel_values_videos[is_img]
                pixel_values_videos = pixel_values_videos.view(-1, pixel_values_videos.shape[-1])
                pixel_values_videos = pixel_values_videos.type(self.visual.get_dtype())
                video_grid_thw = video_grid_thw[is_img]
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
                n_video_features = video_embeds.shape[0]
                if n_video_tokens != n_video_features:
                    raise ValueError(
                        f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                    )
                video_mask = (
                    (input_ids == self.config.video_token_id)
                    .unsqueeze(-1)
                    .expand_as(inputs_embeds)
                    .to(inputs_embeds.device)
                )
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            # add point cloud embeddings (+ B2a gated view-painting for pc&img rows)
            if is_pc is not None and is_pc.sum() > 0 and (past_key_values is None or past_key_values.get_seq_length() == 0):
                point_embeds = self.point_encoder(point_clouds.float()).bfloat16()
                start_idxs = attention_mask.shape[1] - attention_mask.sum(axis=1)
                paint_on = (self.view_paint is not None and video_embeds is not None
                            and vgt_full is not None and is_img is not None
                            and bool((is_pc & is_img).any()))
                # Depth for occlusion-correct view-painting: present in the batch when
                # CADRILLE_VIEW_PAINT_OCCLUSION=1 AND the dataset injected it; None otherwise.
                # When None, paint_row falls back to the coarse in-bounds-only mask (flag-off
                # byte-identity: no depth key -> inputs_depth is None -> _depth_i=None -> unchanged).
                inputs_depth = depth  # (B,V,H,W) float32 or None; None when flag off or no cache yet
                if paint_on:
                    from b2a_paint import video_token_offsets
                    merge = self.config.vision_config.spatial_merge_size
                    ntok, voffset = video_token_offsets(vgt_full, is_img, merge)  # fix 2: order follows is_img
                for i, start_idx in enumerate(start_idxs):
                    if is_pc[i]:
                        pe_i = point_embeds[i]
                        if paint_on and bool(is_img[i]):
                            off = int(voffset[i]); n = int(ntok[i])
                            ve_i = video_embeds[off:off + n]                       # this row's post-merge tokens
                            gh = int(vgt_full[i, 1]) // merge
                            gw = int(vgt_full[i, 2]) // merge
                            _depth_i = inputs_depth[i] if inputs_depth is not None else None
                            pe_i = self.view_paint.paint_row(pe_i, ve_i, point_clouds[i], (gh, gw), depth=_depth_i)
                        inputs_embeds[i, start_idx:start_idx + point_embeds.shape[1], :] = pe_i

            # L2 mesh graft: fill mesh-token block for rows with is_mesh set (prefill only)
            if (self.mesh_modality and is_mesh is not None and bool(is_mesh.any())
                    and (past_key_values is None or past_key_values.get_seq_length() == 0)):
                n_pts = point_clouds.shape[1]  # collate always provides point_clouds
                inputs_embeds = self._mesh_grafted_embeds(
                    inputs_embeds, mesh_latents, is_mesh, attention_mask,
                    is_pc, n_pts, mesh_ctrl_code)

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        # if we get 4D attention mask we cannot calculate rope deltas anymore. TODO @raushan fixme
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            # calculate RoPE index once per generation in the pre-fill stage only
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids, image_grid_thw, video_grid_thw, attention_mask,
                    point_clouds=point_clouds, is_pc=is_pc
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = cache_position[0] + self.rope_deltas if cache_position is not None else 0
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                    delta = delta.to(position_ids.device)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Upcast to float if we need to compute the loss to avoid potential precision issues
            logits = logits.float()
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )

    def prepare_inputs_for_generation(self, *args, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(*args, **kwargs)
        # Forward only the pc/modality kwargs that were actually supplied, so a generic
        # generate() caller that does not pass them does not hit a KeyError (the project eval
        # always passes all three, so its behavior is unchanged).
        for k in ('point_clouds', 'is_pc', 'is_img', 'mesh_latents', 'is_mesh', 'mesh_ctrl_code', 'depth'):
            if k in kwargs:
                model_inputs[k] = kwargs[k]
        return model_inputs
