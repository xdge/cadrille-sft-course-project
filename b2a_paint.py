"""B2a: gated view-painting for cadrille.

Inject post-merger ViT features into point-cloud tokens at each FPS point's
projected pixel across the 4 rendered views, through an EPNet sigmoid channel
gate times a Flamingo zero-init tanh(alpha) scalar.

Design choices (grounded in the verified model geometry):
- Sample POST-merger video features (1536-d, one token per 28px region). The
  visual tower output is already hidden_size and available in forward, so this
  needs no hook into self.visual. (The fusion report's ~1280-d variant taps the
  pre-merger ViT; post-merger is coarser but far simpler and is what we expose
  for review.)
- Step-0 identity is exact: alpha = nn.Parameter(zeros), tanh(0) = 0, so
  delta = 0 * gate * proj(painted) is the exact zero tensor (IEEE + bf16) and
  point_embeds + delta == point_embeds bit-for-bit, independent of feat_proj /
  gate init or of any projection / visibility value (no NaN/Inf at init).

The three review fixes live here + in the cadrille.forward hook:
  (1) per-row video_grid_thw captured BEFORE the [is_img] filter,
  (2) pc&img rows mapped to their video_embeds chunk via cumulative token offsets
      over is_img rows (NOT positional B-index),
  (3) projection done in the realized resized frame (grid_hw * 28), so it tracks
      the processor's smart-resize instead of assuming the raw 524px mosaic.
"""
import os
import torch
from torch import nn
import torch.nn.functional as F


# fronts + camera match render_p3d.render_views exactly
_FRONTS = ((1, 1, 1), (-1, -1, -1), (-1, 1, -1), (1, -1, 1))
_AT = (0.5, 0.5, 0.5)
_MERGE_PX = 28  # patch_size(14) * spatial_merge_size(2)


def video_token_offsets(video_grid_thw_full, is_img, merge_size=2):
    """Map each row to its slice in the flat post-merger video_embeds.

    video_grid_thw_full: (B,3) PRE-[is_img]-filter grid (t,h,w) in patches.
    is_img: (B,) bool. Returns (ntok (B,), offset (B,)) where, for an is_img row i,
    video_embeds[offset[i] : offset[i]+ntok[i]] are that row's post-merge tokens.
    Non-img rows get ntok=0. This is review fix (2): order follows is_img, not B.
    """
    t, h, w = video_grid_thw_full[:, 0], video_grid_thw_full[:, 1], video_grid_thw_full[:, 2]
    ntok = (t * h * w) // (merge_size * merge_size)
    ntok = ntok * is_img.to(ntok.dtype)              # zero for non-img rows
    cum = torch.cumsum(ntok, dim=0)
    offset = cum - ntok                              # exclusive prefix sum
    return ntok, offset


class ViewPaintHead(nn.Module):
    def __init__(self, hidden_size, img_size=128, border=3,
                 camera_distance=-0.9, fov=60.0, merge_size=2, pc_to_img_scale=0.5, occ_eps=0.01):
        super().__init__()
        self.hidden_size = hidden_size
        self.img_size = img_size
        self.border = border
        self.camera_distance = camera_distance
        self.fov = fov
        self.merge_size = merge_size
        # pc-frame -> image-cube scale = normalize_std_pc / normalize_std_img. The default
        # 0.5 matches the shipped 100/200 dataset defaults; pass the true ratio if either
        # normalize_std_* changes, else mosaic_px samples the wrong pixels (silent, no error).
        self.pc_to_img_scale = pc_to_img_scale
        self.occ_eps = occ_eps   # absolute camera-z visibility slack; ~0.5% of the ~[0.7,1.8] z-range for the default cube geometry, tuned on the cube occlusion test; revisit for slanted real CAD surfaces
        self.feat_proj = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Linear(hidden_size, hidden_size)
        self.alpha = nn.Parameter(torch.zeros(1))     # Flamingo zero-init gate
        self._cams = None                              # lazily built per device
        self._expected_grid = None                     # lazily computed (img_size -> token grid)

    def _check_grid(self, gh, gw):
        """Fail loud if the realized video-token grid doesn't match this head's img_size
        (e.g. CADRILLE_IMG_SIZE=256 head used with a 128px render) -> wrong projection."""
        if self._expected_grid is None:
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
            mosaic = 2 * (self.img_size + 2 * self.border)
            factor = self.merge_size * 14
            h, w = smart_resize(mosaic, mosaic, factor=factor,
                                min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
            self._expected_grid = (h // factor, w // factor)
            # project() reuses the height-derived `resized` on x, and the head hardwires a 2x2
            # 4-view mosaic; both require a SQUARE token grid. The mosaic is square by
            # construction, so assert it rather than silently distorting a future layout.
            assert self._expected_grid[0] == self._expected_grid[1], (
                f'ViewPaintHead assumes a square video-token grid, got {self._expected_grid}')
        if (gh, gw) != self._expected_grid:
            raise RuntimeError(
                f'ViewPaintHead img_size={self.img_size} expects a {self._expected_grid} video-token grid '
                f'but got ({gh}, {gw}): the head img_size does not match the rendered image. Set '
                f'CADRILLE_IMG_SIZE (or ViewPaintHead img_size) to the training/render img_size.')

    # ---- geometry -------------------------------------------------------
    def _cameras(self, device):
        if self._cams is not None and self._cams[0].device == device:
            return self._cams
        from pytorch3d.renderer import look_at_view_transform, FoVPerspectiveCameras
        at = torch.tensor([_AT], dtype=torch.float32, device=device)
        cams = []
        for front in _FRONTS:
            f = torch.tensor(front, dtype=torch.float32, device=device)
            eye = (at[0] + f * self.camera_distance)[None]
            R, T = look_at_view_transform(eye=eye, at=at, up=((0.0, -1.0, 0.0),), device=device)
            cams.append(FoVPerspectiveCameras(device=device, R=R, T=T, fov=self.fov))
        self._cams = cams
        return cams

    def mosaic_px(self, points_pc, depth=None):
        """Project points (pc frame) to mosaic pixel (row, col) per view + mask.
        depth: optional (V,H,W) per-view cached depth. When CADRILLE_VIEW_PAINT_OCCLUSION=1
        AND depth is given, the mask is in-bounds AND visible (point view-z <= depth+eps);
        otherwise it is in-bounds only (current behavior, byte-identical)."""
        occ = depth is not None and os.environ.get("CADRILLE_VIEW_PAINT_OCCLUSION") == "1"
        pts_img = points_pc.float() * self.pc_to_img_scale + 0.5
        tile = self.img_size + 2 * self.border
        mosaic = 2 * tile
        cams = self._cameras(points_pc.device)
        if occ:
            # Fail loud on a depth cache built at a different img_size than this head
            # (_check_grid guards the video-token grid, not the depth tensor); a silent
            # mismatch would .clamp-sample the wrong pixels and mismeasure visibility.
            assert tuple(depth.shape) == (len(cams), self.img_size, self.img_size), (
                f'ViewPaintHead occlusion depth shape {tuple(depth.shape)} != expected '
                f'{(len(cams), self.img_size, self.img_size)}: the depth cache img_size must '
                f'match the head img_size.')
            depth = depth.to(points_pc.device)
        rows, cols, masks = [], [], []
        for k, cam in enumerate(cams):
            scr = cam.transform_points_screen(pts_img[None], image_size=((self.img_size, self.img_size),))[0]
            u, v = scr[:, 0], scr[:, 1]
            inb = (u >= 0) & (u < self.img_size) & (v >= 0) & (v < self.img_size)
            if occ:
                view_z = cam.get_world_to_view_transform().transform_points(pts_img[None])[0][:, 2]
                ui = u.round().clamp(0, self.img_size - 1).long()
                vi = v.round().clamp(0, self.img_size - 1).long()
                dk = depth[k]
                visible = view_z <= dk[vi, ui] + self.occ_eps
                inb = inb & visible
            rows.append((k // 2) * tile + self.border + v)
            cols.append((k % 2) * tile + self.border + u)
            masks.append(inb)
        return torch.stack(rows, 0), torch.stack(cols, 0), torch.stack(masks, 0), mosaic

    def project(self, points_pc, grid_hw, depth=None):
        """points_pc: (P,3) in pc frame. grid_hw: (gh,gw) post-merge token grid.
        Returns sample_grid (V,P,2) in grid_sample [-1,1] convention and mask (V,P)."""
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        rows, cols, mask, mosaic = self.mosaic_px(points_pc, depth)
        resized = gh * _MERGE_PX                            # realized resized frame (fix 3)
        gx = (cols * resized / mosaic / _MERGE_PX) / gw * 2 - 1   # token grid -> [-1,1]
        gy = (rows * resized / mosaic / _MERGE_PX) / gh * 2 - 1
        return torch.stack([gx, gy], dim=-1), mask

    # ---- painting -------------------------------------------------------
    def paint_row(self, point_embeds, video_tokens, points_pc, grid_hw, depth=None):
        """point_embeds: (P,H) one pc row. video_tokens: (gh*gw,H) same row's image,
        or None. Returns painted (P,H); == point_embeds at init (alpha=0)."""
        if video_tokens is None:
            return point_embeds
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        self._check_grid(gh, gw)
        feat_grid = video_tokens.view(1, gh, gw, self.hidden_size).permute(0, 3, 1, 2).float()  # (1,H,gh,gw)
        sample_grid, mask = self.project(points_pc, grid_hw, depth)                              # (V,P,2),(V,P)
        V, P = mask.shape
        samp = F.grid_sample(feat_grid.expand(V, -1, -1, -1), sample_grid.unsqueeze(1),
                             align_corners=False, padding_mode='zeros')                          # (V,H,1,P)
        samp = samp[:, :, 0, :].permute(0, 2, 1)                                                 # (V,P,H)
        samp = samp * mask.unsqueeze(-1).float()
        vis = mask.float().sum(0).clamp(min=1.0).unsqueeze(-1)                                   # (P,1)
        painted = (samp.sum(0) / vis).to(self.feat_proj.weight.dtype)                            # mean over visible views, in module dtype
        g = torch.sigmoid(self.gate(painted))
        delta = torch.tanh(self.alpha) * g * self.feat_proj(painted)
        return point_embeds + delta.to(point_embeds.dtype)
