"""
Batch face masking utility powered by MediaPipe FaceMesh.

The script generates binary face masks (1 inside face polygon, 0 elsewhere).

Usage:
    python -m utils.face_masking --input_dir <raw_images> --output_dir <processed>
"""

from __future__ import annotations

import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import argparse
import logging
from pathlib import Path
from typing import Any, List, Optional, Sequence, cast

import cv2  # type: ignore[import]
import numpy as np
from PIL import Image
from utils.landmark_utils import (  # type: ignore[import]
    build_face_mesh,
    extract_face_polygon,
    polygon_to_mask,
)

try:
    import OpenImageIO as oiio  # type: ignore[import]
    oiio = cast(Any, oiio)
    OIIO_AVAILABLE = True
except ImportError:
    oiio = None  # type: ignore[assignment]
    OIIO_AVAILABLE = False

LOGGER = logging.getLogger("face_masking")
cv2 = cast(Any, cv2)
_cv2_imread = getattr(cv2, "imread")
_cv2_cvtColor = getattr(cv2, "cvtColor")
_cv2_imwrite = getattr(cv2, "imwrite")
IMREAD_UNCHANGED = getattr(cv2, "IMREAD_UNCHANGED")
IMREAD_COLOR = getattr(cv2, "IMREAD_COLOR")
COLOR_BGR2RGB = getattr(cv2, "COLOR_BGR2RGB")
_cv2_error = getattr(cv2, "error", type("Cv2Error", (Exception,), {}))


def list_images(root: Path, extensions: Sequence[str]) -> List[Path]:
    """Return all image files under root matching provided extensions."""
    extensions_lower = {ext.lower() for ext in extensions}
    files: List[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions_lower:
            files.append(path)
    return sorted(files)

def prepare_output_dir(output_dir: Path) -> Path:
    """Create output directory and return it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def tonemap_hdr_to_uint8(
    image: np.ndarray, percentile_low: float, percentile_high: float, gamma: float
) -> np.ndarray:
    """Tonemap HDR float image into uint8 BGR."""
    hdr = image.astype(np.float32)
    if hdr.ndim == 2:
        hdr = hdr[..., None]
    if hdr.shape[2] > 3:
        hdr = hdr[..., :3]

    valid = hdr[np.isfinite(hdr)]
    if valid.size == 0:
        return np.zeros((*hdr.shape[:2], 3), dtype=np.uint8)

    low_val = np.percentile(valid, percentile_low)
    high_val = np.percentile(valid, percentile_high)

    if high_val <= low_val + 1e-6:
        low_val = np.min(valid)
        high_val = np.max(valid)
        if high_val <= low_val + 1e-6:
            return np.zeros((*hdr.shape[:2], 3), dtype=np.uint8)

    norm = (hdr - low_val) / max(high_val - low_val, 1e-6)
    norm = np.clip(norm, 0.0, 1.0)
    if gamma > 0:
        norm = np.power(norm, 1.0 / gamma)

    ldr = (norm * 255.0).astype(np.uint8)
    if ldr.shape[2] == 1:
        ldr = np.repeat(ldr, 3, axis=2)
    return ldr


def load_exr_via_oiio(image_path: Path) -> Optional[np.ndarray]:
    """Read EXR via OpenImageIO if available."""
    if not OIIO_AVAILABLE:
        return None
    ImageInput = getattr(oiio, "ImageInput", None)
    if ImageInput is None:
        return None
    inp = ImageInput.open(str(image_path))  # type: ignore[attr-defined]
    if not inp:
        return None
    try:
        spec = inp.spec()
        pixels = inp.read_image(format="float")  # type: ignore[attr-defined]
    finally:
        inp.close()
    if pixels is None:
        return None
    array = np.array(pixels, dtype=np.float32).reshape((spec.height, spec.width, spec.nchannels))
    if spec.nchannels >= 3:
        array = array[:, :, :3]
    return array


def read_image_for_landmarks(
    image_path: Path,
    percentile_low: float,
    percentile_high: float,
    gamma: float,
) -> Optional[np.ndarray]:
    """Load image for MediaPipe, tonemapping HDR inputs if needed."""
    ext = image_path.suffix.lower()

    if ext == ".exr":
        try:
            raw = _cv2_imread(str(image_path), IMREAD_UNCHANGED)
        except _cv2_error as exc:  # type: ignore[arg-type]
            LOGGER.warning("OpenCV EXR read failed (%s). Falling back to OIIO/PIL loader.", exc)
            raw = None
        if raw is None:
            raw = load_exr_via_oiio(image_path)
        if raw is None:
            image_rgb = np.array(Image.open(image_path).convert("RGB"))
            return image_rgb[..., ::-1].copy()
        if raw.ndim == 2:
            raw = raw[..., None]
        hdr = raw[..., :3] if raw.shape[2] >= 3 else raw
        ldr = tonemap_hdr_to_uint8(hdr, percentile_low, percentile_high, gamma)
        return ldr

    image_bgr = _cv2_imread(str(image_path), IMREAD_COLOR)
    if image_bgr is None:
        image_rgb = np.array(Image.open(image_path).convert("RGB"))
        return image_rgb[..., ::-1].copy()

    if image_bgr.dtype != np.uint8:
        image_bgr = tonemap_hdr_to_uint8(image_bgr, percentile_low, percentile_high, gamma)
    return image_bgr


def apply_face_mask(
    image_bgr: np.ndarray,
    polygon: np.ndarray,
) -> np.ndarray:
    """
    Generate binary mask from face polygon.

    Returns:
        mask: binary mask (1 inside face polygon, 0 elsewhere)
    """
    mask = polygon_to_mask(polygon, image_bgr.shape[:2])
    return mask


def process_image(
    mesh,
    image_path: Path,
    margin: float,
    percentile_low: float,
    percentile_high: float,
    gamma: float,
) -> Optional[np.ndarray]:
    """Run mediapipe, return mask or None if no face."""
    image_bgr = read_image_for_landmarks(
        image_path, percentile_low, percentile_high, gamma
    )
    if image_bgr is None:
        return None

    image_rgb = _cv2_cvtColor(image_bgr, COLOR_BGR2RGB)
    results = mesh.process(image_rgb)

    if not results.multi_face_landmarks:
        LOGGER.warning("No face landmarks detected: %s", image_path.name)
        return None

    polygon = extract_face_polygon(
        results.multi_face_landmarks[0].landmark,
        image_bgr.shape[:2],
        margin=margin,
    )
    if polygon is None:
        LOGGER.warning("Unable to build face polygon: %s", image_path.name)
        return None

    mask = apply_face_mask(image_bgr, polygon)
    return mask


def save_mask(
    image_path: Path,
    mask: np.ndarray,
    output_dir: Path,
):
    """Save mask directly in output_dir with original filename."""
    mask_filename = image_path.stem + ".png"
    mask_target = output_dir / mask_filename
    _cv2_imwrite(str(mask_target), (mask * 255).astype(np.uint8))


def run_batch(
    input_dir: Path,
    output_dir: Path,
    margin: float,
    refine_landmarks: bool,
    max_faces: int,
    percentile_low: float,
    percentile_high: float,
    gamma: float,
):
    output_dir = prepare_output_dir(output_dir)
    image_paths = list_images(
        input_dir, extensions=(".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".exr")
    )

    if not image_paths:
        LOGGER.warning("No images found in %s", input_dir)
        return

    LOGGER.info("Processing %d images from %s", len(image_paths), input_dir)

    with build_face_mesh(
        max_num_faces=max_faces, refine_landmarks=refine_landmarks
    ) as mesh:
        for image_path in image_paths:
            mask = process_image(
                mesh,
                image_path,
                margin,
                percentile_low,
                percentile_high,
                gamma,
            )
            if mask is None:
                continue
            save_mask(image_path, mask, output_dir)

    LOGGER.info("Face masking complete. Outputs stored in %s", output_dir)


def configure_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MediaPipe face masking")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument(
        "--margin",
        type=float,
        default=0.2,
        help="Relative expansion applied to the face polygon (default: 0.2)",
    )
    parser.add_argument(
        "--refine_landmarks",
        action="store_true",
        help="Enable iris landmarks (slower, more accurate contour).",
    )
    parser.add_argument(
        "--max_faces",
        type=int,
        default=1,
        help="Maximum number of faces to consider per frame.",
    )
    parser.add_argument(
        "--tonemap_low",
        type=float,
        default=1.0,
        help="Lower percentile for HDR tonemapping (EXR inputs).",
    )
    parser.add_argument(
        "--tonemap_high",
        type=float,
        default=99.0,
        help="Upper percentile for HDR tonemapping (EXR inputs).",
    )
    parser.add_argument(
        "--tonemap_gamma",
        type=float,
        default=2.2,
        help="Gamma applied after percentile tonemapping (EXR inputs).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None):
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_logging(args.verbose)

    if not args.input_dir.exists():
        parser.error(f"input_dir not found: {args.input_dir}")

    run_batch(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        margin=args.margin,
        refine_landmarks=args.refine_landmarks,
        max_faces=args.max_faces,
        percentile_low=args.tonemap_low,
        percentile_high=args.tonemap_high,
        gamma=args.tonemap_gamma,
    )


if __name__ == "__main__":
    main()

