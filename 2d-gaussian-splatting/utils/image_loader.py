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

import os
import numpy as np
from PIL import Image

try:
    import OpenImageIO as oiio
    OIIO_AVAILABLE = True
except ImportError:
    OIIO_AVAILABLE = False
    print("Warning: OpenImageIO not available. EXR files will not be supported.")

def load_image(image_path):
    """
    Load image hỗ trợ EXR (16/32-bit HDR) và format thông thường (PNG, JPG)
    Tự động tìm file .exr nếu path gốc không tồn tại (hỗ trợ train EXR với COLMAP database PNG)
    """
    # Tìm file thực tế nếu path gốc không tồn tại
    if not os.path.exists(image_path):
        base_name = os.path.splitext(image_path)[0]
        for ext in ['.exr', '.EXR', '.png', '.PNG', '.jpg', '.JPG', '.jpeg', '.JPEG']:
            test_path = base_name + ext
            if os.path.exists(test_path):
                image_path = test_path
                break
    
    ext = os.path.splitext(image_path)[1].lower()
    
    # Đọc EXR bằng OpenImageIO (giữ HDR data)
    if ext == '.exr' and OIIO_AVAILABLE:
        inp = oiio.ImageInput.open(image_path)
        if not inp:
            raise ValueError(f"Cannot open EXR: {image_path}")
        
        spec = inp.spec()
        pixels = inp.read_image(0, 0, 0, spec.nchannels, "float")
        inp.close()
        
        if pixels is None:
            raise ValueError(f"Failed to read EXR: {image_path}")
        
        # Reshape và lấy RGB channels
        pixels = np.array(pixels).reshape(spec.height, spec.width, spec.nchannels)
        if spec.nchannels >= 3:
            pixels = pixels[:, :, :3]
        
        # Center-weighted exposure so the face (center area) is well lit
        h, w = pixels.shape[:2]
        cy0, cy1 = int(h * 0.35), int(h * 0.65)
        cx0, cx1 = int(w * 0.35), int(w * 0.65)
        center = pixels[cy0:cy1, cx0:cx1]

        # Luminance in linear HDR space
        lum = 0.2126 * center[..., 0] + 0.7152 * center[..., 1] + 0.0722 * center[..., 2]
        center_ref = np.percentile(lum, 50)  # median luminance in center
        target = 0.6  # desired median after exposure
        gain = target / max(center_ref, 1e-6)

        # Apply exposure gain globally
        pixels = pixels * gain

        # Reinhard tone mapping to preserve highlights, then convert to sRGB
        pixels = pixels / (1.0 + pixels)
        pixels = np.clip(pixels, 0.0, 1.0) ** (1.0 / 2.2)

        return Image.fromarray((pixels * 255.0).astype(np.uint8), 'RGB')
    
    # Đọc format khác bằng PIL
    return Image.open(image_path)

