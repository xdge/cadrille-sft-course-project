"""Headless pytorch3d renderer for cadrille's 4-view image modality.

Renders shaded views of a mesh on the GPU with no X server / Mesa / open3d GL
context, matching the camera setup of the original open3d `mesh_to_image`
(lookat at the unit-cube center, yellow material, white background; the only
black is the deliberate 3px border drawn around each tile).

Follows the full open3d `mesh_to_image` protocol:
- rasterize at 500x500, anti-aliased downsample to `img_size` via skimage (order=2)
- white background
- open3d's camera roll (its manual extrinsic puts world-up image-down, i.e. a
  180-degree in-plane rotation vs a natural look_at)
Known, deliberate difference: open3d's legacy GL stack shows a navy artifact
on some recessed/near-coincident CAD features (z-fighting winner hitting a
legacy shader path; forensically it is NOT backface color, NOT a blue light,
NOT albedo shading). We render those surfaces physically instead.
"""
import numpy as np
import skimage.transform
import torch
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    look_at_view_transform,
    FoVPerspectiveCameras,
    PointLights,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftPhongShader,
    TexturesVertex,
    BlendParams,
)

import torch.utils.data as _tud
_LOOKAT = (0.5, 0.5, 0.5)


def _resolve_device():
    # A forked DataLoader worker cannot safely (re)initialize CUDA; render on CPU
    # there to avoid fork/CUDA crashes. Prefer num_workers=0 or a prebuilt cache so
    # this slow CPU path is not hit at scale.
    if torch.cuda.is_available() and _tud.get_worker_info() is None:
        return torch.device('cuda')
    return torch.device('cpu')


def render_views(vertices, faces, fronts, camera_distance, img_size,
                 color=(1.0, 1.0, 0.533), supersample_size=500):
    """Render one shaded view per entry in `fronts`.

    Args mirror the original open3d path: `fronts` is a list of 3-vectors,
    `camera_distance` is the (negative) eye offset along `front`, `img_size`
    is the square output size. Returns a list of HxWx3 uint8 numpy arrays
    (yellow mesh on a white background; the 3px tile border is the only black).

    `supersample_size` rasterizes at that resolution and anti-alias
    downsamples to `img_size` (the open3d 500->128 protocol). Pass None to
    rasterize natively at `img_size` (the legacy aliased behavior).
    """
    device = _resolve_device()
    render_size = supersample_size if supersample_size and supersample_size > img_size else img_size
    verts = torch.as_tensor(np.asarray(vertices), dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(np.asarray(faces), dtype=torch.int64, device=device)
    feat = torch.tensor(color, dtype=torch.float32, device=device).expand(verts.shape[0], 3)
    mesh = Meshes(verts=[verts], faces=[faces_t], textures=TexturesVertex([feat]))
    at = torch.tensor([_LOOKAT], dtype=torch.float32, device=device)
    raster = RasterizationSettings(image_size=render_size, blur_radius=0.0, faces_per_pixel=1)
    blend = BlendParams(background_color=(1.0, 1.0, 1.0))
    out = []
    for front in fronts:
        f = torch.tensor(front, dtype=torch.float32, device=device)
        eye = (at[0] + f * camera_distance)[None]
        # up=-Y reproduces open3d's extrinsic roll (world-up maps image-down)
        R, T = look_at_view_transform(eye=eye, at=at, up=((0.0, -1.0, 0.0),), device=device)
        cams = FoVPerspectiveCameras(device=device, R=R, T=T, fov=60.0)
        lights = PointLights(device=device, location=eye)
        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=cams, raster_settings=raster),
            shader=SoftPhongShader(device=device, cameras=cams, lights=lights, blend_params=blend))
        img = renderer(mesh)[0, ..., :3].clamp(0.0, 1.0).detach().cpu().numpy()
        img = (img * 255).astype(np.uint8)
        if render_size != img_size:
            img = skimage.transform.resize(
                img,
                output_shape=(img_size, img_size),
                order=2,
                anti_aliasing=True,
                preserve_range=True).astype(np.uint8)
        out.append(img)
    return out


def render_depth(vertices, faces, fronts, camera_distance, img_size):
    """Per-view nearest-surface depth (camera/view-space z), occlusion-correct.

    Returns (V, img_size, img_size) float32; background pixels are +inf. Uses the
    SAME cameras as render_views (FRONTS/look_at/up=-Y/fov=60, lookat (0.5,0.5,0.5)),
    so the depth lands in the exact frame b2a_paint projects into. Rendered at
    img_size (no supersample): the visibility test compares at the projection res.
    pytorch3d writes zbuf=-1 for empty pixels; we remap those to +inf.
    `camera_distance` is the (negative) eye offset along each front, so the eye
    sits opposite the front direction (look-from-front).
    """
    device = _resolve_device()
    verts = torch.as_tensor(np.asarray(vertices), dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(np.asarray(faces), dtype=torch.int64, device=device)
    mesh = Meshes(verts=[verts], faces=[faces_t])
    at = torch.tensor([_LOOKAT], dtype=torch.float32, device=device)
    raster = RasterizationSettings(image_size=img_size, blur_radius=0.0, faces_per_pixel=1)
    out = []
    # camera setup intentionally mirrors render_views; TODO: extract a shared camera builder if a third view function is added.
    for front in fronts:
        fr = torch.tensor(front, dtype=torch.float32, device=device)
        eye = (at[0] + fr * camera_distance)[None]
        R, T = look_at_view_transform(eye=eye, at=at, up=((0.0, -1.0, 0.0),), device=device)
        cams = FoVPerspectiveCameras(device=device, R=R, T=T, fov=60.0)
        frags = MeshRasterizer(cameras=cams, raster_settings=raster)(mesh)
        z = frags.zbuf[0, ..., 0]
        z = torch.where(z < 0, torch.full_like(z, float("inf")), z)
        out.append(z.detach().cpu().numpy())
    return np.stack(out, 0).astype(np.float32)
