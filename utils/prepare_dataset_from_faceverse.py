"""
Script tạo dataset từ FaceVerse3D sang output với cấu trúc giống dataset cũ.

Quy trình:
1. Xóa các thư mục output cũ nếu bị trùng
2. Scan tất cả datasets trong FaceVerse3D/
3. Với mỗi dataset và camera:
   - Convert env_light_00001.exr → PNG (cho images/)
   - Tạo symlink EXR
   - Copy local_normal.exr → binary_masks/ (thay thế binary_mask)
4. Chạy MediaPipe để tạo face_masks/ (margin=0)
5. Sau khi có face masks, apply lên:
   - RGB images → sfm_mediapipe/train/ours_15000/gt/ và renders/ (PNG với face mask)
   - Normal maps → sfm_mediapipe/train/ours_15000/vis/ (EXR với face mask)
"""

import argparse
import logging
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

import numpy as np
from typing import Any, cast

try:
    import cv2  # type: ignore[import]
    cv2 = cast(Any, cv2)
    _cv2_imread = getattr(cv2, "imread")
    _cv2_imwrite = getattr(cv2, "imwrite")
    _cv2_cvtColor = getattr(cv2, "cvtColor")
    _cv2_resize = getattr(cv2, "resize")
    IMREAD_COLOR = getattr(cv2, "IMREAD_COLOR")
    IMREAD_GRAYSCALE = getattr(cv2, "IMREAD_GRAYSCALE")
    COLOR_BGR2RGB = getattr(cv2, "COLOR_BGR2RGB")
    COLOR_RGB2BGR = getattr(cv2, "COLOR_RGB2BGR")
    INTER_NEAREST = getattr(cv2, "INTER_NEAREST")
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    _cv2_imread = None
    _cv2_imwrite = None
    _cv2_cvtColor = None
    _cv2_resize = None
    IMREAD_COLOR = None
    IMREAD_GRAYSCALE = None
    COLOR_BGR2RGB = None
    COLOR_RGB2BGR = None
    INTER_NEAREST = None

try:
    import OpenImageIO as oiio
    OIIO_AVAILABLE = True
except ImportError:
    oiio = None
    OIIO_AVAILABLE = False

LOGGER = logging.getLogger(__name__)

# Danh sách dataset cần xóa
DATASETS_TO_DELETE = [
    "003_01", "004_01", "005_02", "008_02", "010_02", "012_02", "014_02",
    "016_02", "017_01", "017_02", "019_01", "019_02", "021_02", "022_01",
    "024_02", "025_01", "025_02", "028_02", "029_01", "029_02", "030_01",
    "033_01", "035_01", "035_02", "036_01", "038_01", "038_02", "040_01",
    "041_02", "043_01", "043_02", "046_02", "049_02", "051_02", "052_02",
    "053_02", "054_02", "055_01", "056_01", "056_02", "057_01", "058_02",
    "059_01", "059_02", "060_02", "062_01", "062_02", "065_02", "066_01",
    "067_01", "068_01", "068_02", "071_02", "072_02", "073_01", "073_02",
    "075_01", "076_02", "079_01", "079_02", "080_01", "081_01", "082_01",
    "083_01", "084_01", "084_02", "085_01", "086_01", "086_02", "087_01",
    "088_02", "089_01", "089_02", "091_01", "091_02", "092_01", "092_02",
    "093_01", "093_02", "094_01", "094_02", "095_01", "095_02", "097_01",
    "097_02", "098_01", "099_01", "100_02", "101_01", "101_02", "102_01",
    "102_02", "103_01", "104_01", "104_02", "105_01", "105_02", "106_02",
    "107_01", "107_02", "108_01", "108_02", "110_01", "110_02", "064_01",
]

ENV_NAME = "env_light_00001"


def run_command(cmd: List[str], check: bool = True) -> bool:
    """Chạy command và log kết quả."""
    try:
        result = subprocess.run(
            cmd, check=check, capture_output=True, text=True
        )
        if result.returncode != 0:
            LOGGER.warning(f"Command failed: {' '.join(cmd)}")
            LOGGER.warning(f"Error: {result.stderr}")
            return False
        return True
    except Exception as e:
        LOGGER.error(f"Error running command {' '.join(cmd)}: {e}")
        return False


def convert_exr_to_png(exr_path: Path, png_path: Path, is_mask: bool = False) -> bool:
    """
    Convert EXR sang PNG dùng oiiotool.
    
    Args:
        exr_path: Đường dẫn file EXR input
        png_path: Đường dẫn file PNG output
        is_mask: True nếu là binary mask (không tonemap)
    """
    png_path.parent.mkdir(parents=True, exist_ok=True)
    
    if is_mask:
        # Binary mask: chỉ lấy channel 0, không tonemap
        cmd = [
            "oiiotool",
            str(exr_path),
            "--ch", "0",
            "--clamp:min=0:max=1",
            "-d", "uint8",
            "-o", str(png_path)
        ]
    else:
        # RGB image: tonemap với gamma correction
        cmd = [
            "oiiotool",
            str(exr_path),
            "--clamp:min=0:max=1",
            "--colorconvert", "linear", "sRGB",
            "--powc", "0.4545",
            "-d", "uint8",
            "-o", str(png_path)
        ]
    
    return run_command(cmd, check=False)


def convert_normal_exr_to_png(exr_path: Path, png_path: Path) -> bool:
    """
    Convert normal map EXR sang PNG.
    Normal map thường có giá trị trong range [-1, 1], cần convert về [0, 1] để hiển thị.
    
    Args:
        exr_path: Đường dẫn file EXR input (normal map)
        png_path: Đường dẫn file PNG output
    """
    png_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Normal map: convert [-1, 1] -> [0, 1] bằng cách (normal + 1) / 2
    # Sau đó clamp và convert sang uint8
    cmd = [
        "oiiotool",
        str(exr_path),
        "--addc", "1.0",  # normal + 1
        "--mulc", "0.5",  # (normal + 1) / 2
        "--clamp:min=0:max=1",
        "-d", "uint8",
        "-o", str(png_path)
    ]
    
    return run_command(cmd, check=False)


def load_exr_mask(exr_path: Path) -> Optional[np.ndarray]:
    """Load binary mask từ EXR file."""
    if not OIIO_AVAILABLE:
        # Fallback: dùng OpenCV
        if not CV2_AVAILABLE:
            return None
        mask = _cv2_imread(str(exr_path), cv2.IMREAD_UNCHANGED)
        if mask is not None:
            if mask.ndim == 3:
                mask = mask[:, :, 0]  # Lấy channel đầu
            return mask.astype(np.float32) / 255.0
        return None
    
    try:
        ImageInput = getattr(oiio, "ImageInput", None)
        if ImageInput is None:
            return None
        inp = ImageInput.open(str(exr_path))
        if not inp:
            return None
        try:
            spec = inp.spec()
            pixels = inp.read_image(format="float")
        finally:
            inp.close()
        if pixels is None:
            return None
        # Reshape array: nếu nchannels=1 thì shape là (H, W), nếu >1 thì (H, W, C)
        if spec.nchannels == 1:
            array = np.array(pixels, dtype=np.float32).reshape((spec.height, spec.width))
        else:
            array = np.array(pixels, dtype=np.float32).reshape((spec.height, spec.width, spec.nchannels))
            # Lấy channel đầu cho binary mask
            array = array[:, :, 0]
        return array
    except Exception as e:
        LOGGER.warning(f"Failed to load EXR mask {exr_path}: {e}")
        return None


def apply_mask_to_image(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Apply binary mask lên ảnh: chỉ giữ phần có mask=1, background=0.
    
    Args:
        image: Ảnh RGB [H, W, 3] hoặc [H, W] (uint8, 0-255)
        mask: Binary mask [H, W] (0-1 range hoặc 0-255)
    
    Returns:
        Ảnh đã apply mask (background = 0), dtype uint8
    """
    # Đảm bảo mask có cùng shape với image
    if image.shape[:2] != mask.shape[:2]:
        LOGGER.warning(f"Shape mismatch: image {image.shape[:2]} vs mask {mask.shape[:2]}")
        # Resize mask nếu cần
        if CV2_AVAILABLE:
            mask = _cv2_resize(mask, (image.shape[1], image.shape[0]), interpolation=INTER_NEAREST)
        else:
            # Fallback: dùng PIL resize
            try:
                from PIL import Image
                Image = cast(Any, Image)
                NEAREST = getattr(Image, "NEAREST", 0)
                mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
                mask_pil = mask_pil.resize((image.shape[1], image.shape[0]), NEAREST)
                mask = np.array(mask_pil).astype(np.float32) / 255.0
            except ImportError:
                LOGGER.warning("PIL not available, cannot resize mask")
                return image
    
    # Normalize mask về 0-1 range
    if mask.max() > 1.0:
        mask = mask.astype(np.float32) / 255.0
    else:
        mask = mask.astype(np.float32)
    
    # Nếu mask max < 1.0 nhưng > 0, scale lên 1.0 (mask có thể bị scale sai)
    if mask.max() > 0 and mask.max() < 1.0:
        mask = mask / mask.max()
    
    # Convert image sang float32 để tính toán chính xác
    image_float = image.astype(np.float32)
    
    # Apply mask
    if image.ndim == 3:
        mask = mask[:, :, np.newaxis]  # [H, W, 1]
    
    masked_image = image_float * mask
    
    # Debug: kiểm tra sau multiply
    if masked_image.max() < 1.0:
        LOGGER.warning(f"Masked image max is very small: {masked_image.max():.6f}")
        LOGGER.warning(f"Image float min/max: {image_float.min()}, {image_float.max()}")
        LOGGER.warning(f"Mask min/max: {mask.min():.6f}, {mask.max():.6f}")
    
    # Convert lại về uint8
    masked_image = np.clip(masked_image, 0, 255).astype(np.uint8)
    return masked_image


def apply_face_mask_to_normal_exr(normal_exr_path: Path, face_mask_path: Path, output_exr_path: Path) -> bool:
    """
    Apply face mask lên normal map EXR.
    
    Args:
        normal_exr_path: Đường dẫn file normal map EXR input
        face_mask_path: Đường dẫn file face mask PNG
        output_exr_path: Đường dẫn file EXR output
    """
    if not OIIO_AVAILABLE:
        LOGGER.warning("OpenImageIO not available, cannot process EXR")
        return False
    
    try:
        # Load face mask
        if not CV2_AVAILABLE:
            LOGGER.warning("OpenCV not available, cannot load face mask")
            return False
        
        face_mask = _cv2_imread(str(face_mask_path), IMREAD_GRAYSCALE)
        if face_mask is None:
            LOGGER.warning(f"Failed to load face mask {face_mask_path}")
            return False
        
        # Normalize mask về 0-1
        face_mask = face_mask.astype(np.float32) / 255.0
        
        # Load normal map EXR
        ImageInput = getattr(oiio, "ImageInput", None)
        if ImageInput is None:
            return False
        
        inp = ImageInput.open(str(normal_exr_path))
        if not inp:
            LOGGER.warning(f"Failed to open normal map {normal_exr_path}")
            return False
        
        try:
            spec = inp.spec()
            pixels = inp.read_image(format="float")
        finally:
            inp.close()
        
        if pixels is None:
            return False
        
        # Reshape array
        if spec.nchannels == 1:
            normal_array = np.array(pixels, dtype=np.float32).reshape((spec.height, spec.width))
        else:
            normal_array = np.array(pixels, dtype=np.float32).reshape((spec.height, spec.width, spec.nchannels))
        
        # Resize mask nếu cần
        if normal_array.shape[:2] != face_mask.shape[:2]:
            face_mask = _cv2_resize(face_mask, (normal_array.shape[1], normal_array.shape[0]), interpolation=INTER_NEAREST)
        
        # Apply mask
        if normal_array.ndim == 3:
            face_mask = face_mask[:, :, np.newaxis]
        
        masked_normal = normal_array * face_mask
        
        # Save masked normal map EXR
        ImageOutput = getattr(oiio, "ImageOutput", None)
        if ImageOutput is None:
            return False
        
        output_dir = output_exr_path.parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        out = ImageOutput.create(str(output_exr_path))
        if not out:
            LOGGER.warning(f"Failed to create output {output_exr_path}")
            return False
        
        try:
            out.open(str(output_exr_path), spec)
            out.write_image(masked_normal)
        finally:
            out.close()
        
        return True
    except Exception as e:
        LOGGER.error(f"Failed to apply face mask to normal map: {e}")
        return False


def convert_exr_to_vis_formats(exr_path: Path, output_dir: Path, base_name: str) -> bool:
    """
    Convert EXR sang các format trong vis/.
    
    Args:
        exr_path: Đường dẫn file EXR input
        output_dir: Thư mục output
        base_name: Tên base cho output files (không có extension)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Normal maps: chỉ copy EXR, không tạo PNG
    if "normal" in base_name.lower():
        exr_output = output_dir / f"{base_name}.exr"
        try:
            shutil.copy2(exr_path, exr_output)
            return True
        except Exception as e:
            LOGGER.error(f"Failed to copy EXR {exr_path}: {e}")
            return False
    
    # Depth: tạo PNG và TIFF
    if "depth" in base_name.lower():
        # Convert sang PNG
        png_output = output_dir / f"{base_name}.png"
        if not convert_exr_to_png(exr_path, png_output, is_mask=False):
            return False
        
        # Convert sang TIFF
        tiff_output = output_dir / f"{base_name}.tiff"
        cmd = [
            "oiiotool",
            str(exr_path),
            "--clamp:min=0:max=1",
            "-d", "uint16",
            "-o", str(tiff_output)
        ]
        if not run_command(cmd, check=False):
            LOGGER.warning(f"Failed to convert {exr_path} to TIFF")
        
        return True
    
    return False


def delete_old_datasets(output_dir: Path):
    """Xóa các thư mục dataset cũ bị trùng."""
    LOGGER.info("Deleting old datasets...")
    deleted = 0
    for dataset_id in DATASETS_TO_DELETE:
        dataset_path = output_dir / dataset_id
        if dataset_path.exists():
            try:
                shutil.rmtree(dataset_path)
                LOGGER.info(f"Deleted: {dataset_path}")
                deleted += 1
            except Exception as e:
                LOGGER.error(f"Failed to delete {dataset_path}: {e}")
    
    LOGGER.info(f"Deleted {deleted} old datasets")


def scan_faceverse_datasets(faceverse_dir: Path) -> List[Path]:
    """Scan tất cả datasets trong FaceVerse3D."""
    datasets = []
    for dataset_dir in sorted(faceverse_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue
        datasets.append(dataset_dir)
    return datasets


def process_dataset(faceverse_dataset: Path, output_base: Path):
    """
    Xử lý một dataset từ FaceVerse3D.
    
    Args:
        faceverse_dataset: Path đến dataset trong FaceVerse3D (e.g., FaceVerse3D/001_01)
        output_base: Base output directory (e.g., output/)
    """
    dataset_id = faceverse_dataset.name
    output_dataset = output_base / dataset_id / ENV_NAME
    
    LOGGER.info(f"Processing dataset: {dataset_id}")
    
    # Tìm tất cả camera folders
    cam_folders = sorted([d for d in faceverse_dataset.iterdir() 
                          if d.is_dir() and d.name.startswith("cam_")])
    
    if not cam_folders:
        LOGGER.warning(f"No camera folders found in {faceverse_dataset}")
        return
    
    LOGGER.info(f"Found {len(cam_folders)} cameras")
    
    # Tạo các thư mục cần thiết
    images_dir = output_dataset / "images"
    binary_masks_dir = output_dataset / "binary_mask"
    face_masks_dir = output_dataset / "face_masks"
    # Sử dụng sfm_mediapipe/train/ours_15000/ hoặc ours_7000/
    sfm_mediapipe_dir = output_dataset / "sfm_mediapipe" / "train" / "ours_15000"
    gt_dir = sfm_mediapipe_dir / "gt"
    renders_dir = sfm_mediapipe_dir / "renders"
    vis_dir = sfm_mediapipe_dir / "vis"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    binary_masks_dir.mkdir(parents=True, exist_ok=True)
    face_masks_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # Process từng camera
    for cam_idx, cam_folder in enumerate(cam_folders):
        cam_name = cam_folder.name  # cam_00001
        
        # 1. Convert env_light_00001.exr → PNG
        env_exr = cam_folder / f"{ENV_NAME}.exr"
        if not env_exr.exists():
            LOGGER.warning(f"Missing {env_exr}")
            continue
        
        cam_png = images_dir / f"{cam_name}.png"
        if not convert_exr_to_png(env_exr, cam_png, is_mask=False):
            LOGGER.warning(f"Failed to convert {env_exr} to PNG")
            continue
        
        # 2. Tạo symlink EXR
        cam_exr = images_dir / f"{cam_name}.exr"
        try:
            if cam_exr.exists() or cam_exr.is_symlink():
                cam_exr.unlink()
            cam_exr.symlink_to(env_exr.resolve())
        except Exception as e:
            LOGGER.warning(f"Failed to create symlink {cam_exr}: {e}")
        
        # 3. Copy local_normal.exr → binary_masks/ (thay thế binary_mask)
        local_normal_exr = cam_folder / "local_normal.exr"
        idx = cam_idx
        
        if local_normal_exr.exists():
            # Copy local_normal.exr vào binary_masks/ với tên cam
            binary_mask_exr = binary_masks_dir / f"{cam_name}.exr"
            try:
                shutil.copy2(local_normal_exr, binary_mask_exr)
            except Exception as e:
                LOGGER.warning(f"Failed to copy local_normal to binary_masks: {e}")
        else:
            LOGGER.warning(f"Missing {local_normal_exr}")
    
    # 4. Chạy MediaPipe để tạo face_masks/ (cần chạy trước để có face mask)
    LOGGER.info(f"Generating face masks for {dataset_id}...")
    cmd = [
        "python", "-m", "utils.face_masking",
        "--input_dir", str(images_dir),
        "--output_dir", str(face_masks_dir),
        "--margin", "0.0"
    ]
    run_command(cmd, check=False)
    
    # 5. Sau khi có face masks, apply lên RGB và normal map
    for cam_idx, cam_folder in enumerate(cam_folders):
        cam_name = cam_folder.name  # cam_00001
        idx = cam_idx
        
        # Load RGB image
        cam_png = images_dir / f"{cam_name}.png"
        if not cam_png.exists():
            LOGGER.warning(f"Missing RGB image {cam_png}")
            continue
        
        # Load face mask
        face_mask_png = face_masks_dir / f"{cam_name}.png"
        if not face_mask_png.exists():
            LOGGER.warning(f"Missing face mask {face_mask_png}")
            continue
        
        # Apply face mask lên RGB cho gt/ và renders/
        try:
            if not CV2_AVAILABLE:
                LOGGER.error("OpenCV not available, cannot process images")
                continue
            
            rgb_image = _cv2_imread(str(cam_png), IMREAD_COLOR)
            if rgb_image is None:
                LOGGER.warning(f"Failed to load RGB image {cam_png}")
                continue
            
            face_mask = _cv2_imread(str(face_mask_png), IMREAD_GRAYSCALE)
            if face_mask is None:
                LOGGER.warning(f"Failed to load face mask {face_mask_png}")
                continue
            
            # Apply face mask lên RGB
            masked_rgb = apply_mask_to_image(rgb_image, face_mask)
            
            # Save vào gt/ và renders/
            gt_png = gt_dir / f"{idx:05d}.png"
            render_png = renders_dir / f"{idx:05d}.png"
            _cv2_imwrite(str(gt_png), masked_rgb)
            _cv2_imwrite(str(render_png), masked_rgb)
        except Exception as e:
            LOGGER.warning(f"Failed to apply face mask to RGB for {cam_name}: {e}")
        
        # Apply face mask lên normal map cho vis/
        local_normal_exr = cam_folder / "local_normal.exr"
        if local_normal_exr.exists():
            vis_normal_exr = vis_dir / f"normal_local_{idx:05d}.exr"
            if not apply_face_mask_to_normal_exr(local_normal_exr, face_mask_png, vis_normal_exr):
                LOGGER.warning(f"Failed to apply face mask to normal map for {cam_name}")
        else:
            LOGGER.warning(f"Missing {local_normal_exr} for vis/")
    
    LOGGER.info(f"✓ Completed dataset: {dataset_id}")


def main():
    parser = argparse.ArgumentParser(
        description="Tạo dataset từ FaceVerse3D sang output"
    )
    parser.add_argument(
        "--faceverse_dir",
        type=Path,
        default=Path("FaceVerse3D"),
        help="Thư mục FaceVerse3D (default: FaceVerse3D)"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Thư mục output (default: output)"
    )
    parser.add_argument(
        "--skip_delete",
        action="store_true",
        help="Bỏ qua bước xóa dataset cũ"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    
    faceverse_dir = args.faceverse_dir.resolve()
    output_dir = args.output_dir.resolve()
    
    if not faceverse_dir.exists():
        parser.error(f"FaceVerse3D directory not found: {faceverse_dir}")
    
    # Xóa dataset cũ
    if not args.skip_delete:
        delete_old_datasets(output_dir)
    
    # Scan datasets
    LOGGER.info(f"Scanning datasets in {faceverse_dir}...")
    all_datasets = scan_faceverse_datasets(faceverse_dir)
    LOGGER.info(f"Found {len(all_datasets)} total datasets")
    
    # Chỉ process các dataset trong danh sách DATASETS_TO_DELETE
    datasets_to_process = [d for d in all_datasets if d.name in DATASETS_TO_DELETE]
    LOGGER.info(f"Processing {len(datasets_to_process)} datasets from DATASETS_TO_DELETE list")
    
    if not datasets_to_process:
        LOGGER.warning("No datasets to process from DATASETS_TO_DELETE list!")
        return
    
    # Process từng dataset
    for dataset in datasets_to_process:
        try:
            process_dataset(dataset, output_dir)
        except Exception as e:
            LOGGER.error(f"Error processing {dataset.name}: {e}", exc_info=True)
    
    LOGGER.info("=" * 50)
    LOGGER.info("All datasets processed!")
    LOGGER.info(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()

