"""
Convert binary mask EXR files to PNG format for Gaussian Splatting training.

Usage:
    python -m utils.binary_mask_converter --input_dir <exr_masks> --output_dir <png_masks>
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image

try:
    import OpenImageIO as oiio
    OIIO_AVAILABLE = True
except ImportError:
    oiio = None
    OIIO_AVAILABLE = False

LOGGER = logging.getLogger("binary_mask_converter")


def load_exr_via_oiio(image_path: Path) -> Optional[np.ndarray]:
    """Read EXR via OpenImageIO if available."""
    if not OIIO_AVAILABLE:
        return None
    ImageInput = getattr(oiio, "ImageInput", None)
    if ImageInput is None:
        return None
    inp = ImageInput.open(str(image_path))
    if not inp:
        return None
    try:
        spec = inp.spec()
        pixels = inp.read_image(format="float")
    finally:
        inp.close()
    if pixels is None:
        return None
    array = np.array(pixels, dtype=np.float32).reshape((spec.height, spec.width, spec.nchannels))
    # Take first channel for binary mask
    if spec.nchannels >= 1:
        array = array[:, :, 0]
    return array


def convert_exr_to_png(exr_path: Path, output_path: Path) -> bool:
    """Convert single EXR binary mask to PNG."""
    try:
        # Try OpenImageIO first
        mask = load_exr_via_oiio(exr_path)
        
        # Fallback to OpenCV
        if mask is None:
            mask = cv2.imread(str(exr_path), cv2.IMREAD_UNCHANGED)
            if mask is not None and mask.ndim == 3:
                mask = mask[:, :, 0]  # Take first channel
        
        # Fallback to PIL
        if mask is None:
            img = Image.open(exr_path)
            mask = np.array(img.convert("L"))
        
        if mask is None:
            LOGGER.warning(f"Failed to load: {exr_path}")
            return False
        
        # Normalize to 0-255 uint8
        if mask.dtype != np.uint8:
            mask = (mask * 255.0).astype(np.uint8)
            mask = np.clip(mask, 0, 255)
        
        # Save as PNG
        cv2.imwrite(str(output_path), mask)
        return True
        
    except Exception as e:
        LOGGER.error(f"Error converting {exr_path}: {e}")
        return False


def process_directory(input_dir: Path, output_dir: Path):
    """Convert all EXR masks in input_dir to PNG in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all EXR files
    exr_files = sorted(input_dir.glob("*.exr"))
    if not exr_files:
        LOGGER.warning(f"No EXR files found in {input_dir}")
        return
    
    LOGGER.info(f"Converting {len(exr_files)} masks from {input_dir} to {output_dir}")
    
    converted = 0
    for exr_path in exr_files:
        # Output PNG with same base name
        png_path = output_dir / f"{exr_path.stem}.png"
        
        if convert_exr_to_png(exr_path, png_path):
            converted += 1
    
    LOGGER.info(f"Converted {converted}/{len(exr_files)} masks")


def main():
    parser = argparse.ArgumentParser(description="Convert EXR binary masks to PNG")
    parser.add_argument("--input_dir", required=True, type=Path, help="Directory containing EXR masks")
    parser.add_argument("--output_dir", required=True, type=Path, help="Output directory for PNG masks")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    
    args = parser.parse_args()
    
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    
    if not args.input_dir.exists():
        parser.error(f"Input directory not found: {args.input_dir}")
    
    process_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()

