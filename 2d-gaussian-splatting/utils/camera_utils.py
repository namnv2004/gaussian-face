#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from scene.cameras import Camera
import numpy as np
from PIL import Image
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

try:
    import OpenImageIO as oiio  # type: ignore[import]
    OIIO_AVAILABLE = True
except ImportError:
    oiio = None  # type: ignore[assignment]
    OIIO_AVAILABLE = False

WARNED = False

def loadCam(args, id, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.image.size

    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    if len(cam_info.image.split()) > 3:
        import torch

        resized_image_rgb = torch.cat(
            [PILtoTorch(im, resolution) for im in cam_info.image.split()[:3]], dim=0
        )
        loaded_mask = PILtoTorch(cam_info.image.split()[3], resolution)
        gt_image = resized_image_rgb
    else:
        resized_image_rgb = PILtoTorch(cam_info.image, resolution)
        loaded_mask = None
        gt_image = resized_image_rgb

    # Optional external face mask, mode-specific (PNG from Mediapipe or EXR binary mask).
    mask_path = getattr(cam_info, "mask_path", None)
    if mask_path:
        mask_mode = getattr(args, "face_mask_mode", "mediapipe")
        mask_path_str = str(mask_path)
        suffix = mask_path_str.lower().rsplit(".", 1)[-1] if "." in mask_path_str else ""

        if mask_mode == "binary_exr" and suffix == "exr" and OIIO_AVAILABLE:
            # Binary EXR mask: load via OpenImageIO and threshold.
            inp = oiio.ImageInput.open(mask_path_str)  # type: ignore[attr-defined]
            if inp:
                try:
                    spec = inp.spec()
                    pixels = inp.read_image(format="float")  # type: ignore[attr-defined]
                finally:
                    inp.close()

                if pixels is not None:
                    arr = np.array(pixels, dtype=np.float32).reshape(
                        (spec.height, spec.width, spec.nchannels)
                    )
                    if arr.ndim == 3:
                        arr = arr[..., 0]
                    max_val = float(np.nanmax(arr)) if np.isfinite(arr).any() else 1.0
                    if max_val > 1.0 + 1e-3:
                        arr = arr / max_val
                    mask_bin = (arr >= 0.5).astype(np.uint8) * 255
                    mask_image = Image.fromarray(mask_bin, mode="L")
                    mask_tensor = PILtoTorch(mask_image, resolution)
                else:
                    mask_tensor = None
            else:
                mask_tensor = None
        else:
            # Default PNG/JPEG/Mediapipe masks.
            mask_image = Image.open(mask_path_str).convert("L")
            mask_tensor = PILtoTorch(mask_image, resolution)

        if mask_tensor is not None:
            if loaded_mask is not None:
                loaded_mask = loaded_mask * mask_tensor
            else:
                loaded_mask = mask_tensor

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device=args.data_device)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))

    return camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry