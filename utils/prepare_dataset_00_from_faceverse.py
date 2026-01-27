"""
Script tạo dataset_00 trực tiếp từ FaceVerse3D cho face recognition.

Đặc điểm:
1. RGB: env_light_00001.exr (HDR) * dual_mask → lưu EXR
2. Normal: local_normal.exr * dual_mask → lưu EXR
3. Dual mask = binary_mask (từ rendering) * mediapipe_mask (margin=0)
4. Face alignment: căn chỉnh về chính diện bằng affine transform
5. Split: 70/15/15 theo person_id (không overlap)

Output structure:
    regconize_dataset_00/
    ├── train/
    ├── train/
    │   ├── rgb/
    │   │   └── {dataset}_env_light_00001_{cam}.exr
    │   └── normal_maps/
    │       └── {dataset}_env_light_00001_{cam}.exr
    ├── valid/ (same structure)
    ├── test/ (same structure)
    └── person_id_split.json

Usage:
    python -m utils.prepare_dataset_00_from_faceverse \
        --faceverse_dir FaceVerse3D \
        --output_dir regconize_dataset_00
"""

import argparse
import json
import logging
import tempfile
import sys
import os

# Add project root to sys.path to allow direct execution
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import cv2
import numpy as np
from utils.landmark_utils import build_face_mesh, extract_face_polygon, polygon_to_mask
from utils.face_masking import read_image_for_landmarks

# Type casting for cv2
cv2 = cast(Any, cv2)
_cv2_cvtColor = getattr(cv2, "cvtColor")
_cv2_warpAffine = getattr(cv2, "warpAffine")
_cv2_getRotationMatrix2D = getattr(cv2, "getRotationMatrix2D")
_cv2_resize = getattr(cv2, "resize")
COLOR_BGR2RGB = getattr(cv2, "COLOR_BGR2RGB")
INTER_LINEAR = getattr(cv2, "INTER_LINEAR")
INTER_NEAREST = getattr(cv2, "INTER_NEAREST")

try:
    import OpenEXR
    import Imath
    HAS_OPENEXR = True
except ImportError:
    HAS_OPENEXR = False
    print("ERROR: OpenEXR is required for this script")
    exit(1)

LOGGER = logging.getLogger(__name__)


def load_exr(exr_path: Path) -> Optional[np.ndarray]:
    """
    Load EXR file và trả về numpy array [H, W, C] float32.
    Hỗ trợ cả single channel (grayscale) và multi-channel (RGB).
    
    Args:
        exr_path: Path to EXR file
        
    Returns:
        numpy array [H, W, 3] float32 (single channel được replicate thành 3),
        hoặc None nếu lỗi
    """
    if not HAS_OPENEXR or not exr_path.exists():
        return None
    
    try:
        exr_file = OpenEXR.InputFile(str(exr_path))
        header = exr_file.header()
        dw = header['dataWindow']
        width = dw.max.x - dw.min.x + 1
        height = dw.max.y - dw.min.y + 1
        
        # Get available channels từ header
        channels = header['channels'].keys()
        FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
        
        # Case 1: Multi-channel RGB (có R, G, B)
        if 'R' in channels and 'G' in channels and 'B' in channels:
            r_str = exr_file.channel('R', FLOAT)
            g_str = exr_file.channel('G', FLOAT)
            b_str = exr_file.channel('B', FLOAT)
            
            r = np.frombuffer(r_str, dtype=np.float32).reshape((height, width))
            g = np.frombuffer(g_str, dtype=np.float32).reshape((height, width))
            b = np.frombuffer(b_str, dtype=np.float32).reshape((height, width))
            
            rgb = np.stack([r, g, b], axis=2)
            exr_file.close()
            return rgb
        
        # Case 2: Single channel (grayscale) - có thể là 'Y', 'A', 'R', hoặc channel đầu tiên
        # Thử các tên channel phổ biến
        single_channel_names = ['Y', 'A', 'R', 'G', 'B']
        channel_data = None
        
        for ch_name in single_channel_names:
            if ch_name in channels:
                ch_str = exr_file.channel(ch_name, FLOAT)
                channel_data = np.frombuffer(ch_str, dtype=np.float32).reshape((height, width))
                break
        
        # Nếu không tìm thấy, lấy channel đầu tiên
        if channel_data is None and len(channels) > 0:
            first_channel = list(channels)[0]
            ch_str = exr_file.channel(first_channel, FLOAT)
            channel_data = np.frombuffer(ch_str, dtype=np.float32).reshape((height, width))
        
        exr_file.close()
        
        if channel_data is None:
            LOGGER.warning(f"No readable channel found in {exr_path}")
            return None
        
        # Replicate single channel thành 3 channels [H, W, 3]
        rgb = np.stack([channel_data, channel_data, channel_data], axis=2)
        return rgb
        
    except Exception as e:
        LOGGER.error(f"Failed to load EXR {exr_path}: {e}")
        return None


def save_exr(exr_path: Path, data: np.ndarray):
    """
    Save numpy array [H, W, 3] float32 to EXR file.
    
    Args:
        exr_path: Output path
        data: numpy array [H, W, 3] float32
    """
    if not HAS_OPENEXR:
        raise ImportError("OpenEXR is required to save EXR files")
    
    height, width = data.shape[:2]
    
    # Ensure 3 channels
    if data.ndim == 2:
        data = np.stack([data, data, data], axis=2)
    elif data.shape[2] > 3:
        data = data[:, :, :3]
    
    # Create header
    header = OpenEXR.Header(width, height)
    header['channels'] = {
        'R': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
        'G': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
        'B': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
    }
    
    # Convert to bytes
    r = data[:, :, 0].astype(np.float32).tobytes()
    g = data[:, :, 1].astype(np.float32).tobytes()
    b = data[:, :, 2].astype(np.float32).tobytes()
    
    # Write EXR
    exr_file = OpenEXR.OutputFile(str(exr_path), header)
    exr_file.writePixels({'R': r, 'G': g, 'B': b})
    exr_file.close()


def get_face_alignment_transform(
    landmarks: List[Tuple[float, float]], 
    image_shape: Tuple[int, int]
) -> Optional[np.ndarray]:
    """
    Tính affine transform matrix để căn chỉnh face về chính diện.
    
    Pipeline:
    1. Tính tọa độ trung tâm 2 mắt từ landmarks
    2. Tính góc nghiêng (eye-to-eye angle)
    3. Tạo rotation matrix để rotate về 0° (eyes horizontal)
    4. Adjust translation để center face trong frame
    
    Args:
        landmarks: List of (x, y) pixel coordinates từ MediaPipe (468 points)
        image_shape: (height, width) của image
        
    Returns:
        2x3 affine transform matrix, hoặc None nếu không detect được eyes
    """
    # MediaPipe landmark indices cho eyes
    # Left eye: outer corner đến inner corner
    left_eye_indices = [33, 133, 160, 159, 158, 157, 173, 155]
    # Right eye: inner corner đến outer corner  
    right_eye_indices = [362, 263, 389, 386, 385, 384, 398, 382]
    
    try:
        # Tính trung tâm 2 mắt (average của các landmarks)
        left_eye_points = np.array([landmarks[i] for i in left_eye_indices])
        right_eye_points = np.array([landmarks[i] for i in right_eye_indices])
        
        left_eye_center = left_eye_points.mean(axis=0)
        right_eye_center = right_eye_points.mean(axis=0)
        
        # Tính góc nghiêng giữa 2 mắt
        dY = right_eye_center[1] - left_eye_center[1]
        dX = right_eye_center[0] - left_eye_center[0]
        angle = np.degrees(np.arctan2(dY, dX))
        
        # Trung điểm giữa 2 mắt (rotation center)
        eyes_center = (
            (left_eye_center[0] + right_eye_center[0]) / 2,
            (left_eye_center[1] + right_eye_center[1]) / 2
        )
        
        # Get rotation matrix (rotate quanh eyes_center, scale=1.0)
        H, W = image_shape
        M = _cv2_getRotationMatrix2D(eyes_center, angle, scale=1.0)
        
        # Adjust translation để center face:
        # - Eyes nằm ở giữa theo chiều ngang (W/2)
        # - Eyes nằm ở 1/3 trên theo chiều dọc (H/3)
        M[0, 2] += (W / 2 - eyes_center[0])
        M[1, 2] += (H / 3 - eyes_center[1])
        
        return M
        
    except (IndexError, ValueError) as e:
        LOGGER.warning(f"Failed to compute alignment transform: {e}")
        return None


def align_image(image: np.ndarray, M: np.ndarray) -> np.ndarray:
    """
    Apply affine transform to image (works for RGB, Normal, Mask).
    
    Args:
        image: Input image [H, W] or [H, W, C]
        M: 2x3 affine transform matrix
        
    Returns:
        Aligned image with same shape
    """
    H, W = image.shape[:2]
    return _cv2_warpAffine(image, M, (W, H), flags=INTER_LINEAR, borderValue=0)


def get_face_bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Tính bounding box của face region từ mask.
    
    Args:
        mask: Binary mask [H, W] float32 [0, 1]
        
    Returns:
        (x_min, y_min, x_max, y_max) hoặc None nếu không có face region
    """
    # Tìm tất cả pixels có mask > 0.5
    mask_binary = (mask > 0.5).astype(np.uint8)
    
    # Tìm bounding box
    coords = np.column_stack(np.where(mask_binary > 0))
    
    if len(coords) == 0:
        return None
    
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    
    return (int(x_min), int(y_min), int(x_max), int(y_max))


def crop_and_resize_to_200x200(
    image: np.ndarray, 
    mask: np.ndarray,
    target_size: int = 200
) -> np.ndarray:
    """
    Crop face region từ masked image và resize về 200x200.
    Face sẽ được căn chỉnh ở trung tâm với khung hình vuông để giữ aspect ratio.
    Phần thiếu sẽ được pad bằng 0.
    
    Args:
        image: Image array [H, W, C] hoặc [H, W] float32
        mask: Binary mask [H, W] float32 [0, 1]
        target_size: Target size (default: 200)
        
    Returns:
        Cropped and resized image [target_size, target_size, C] hoặc [target_size, target_size]
    """
    # Get face bounding box
    bbox = get_face_bbox_from_mask(mask)
    if bbox is None:
        # Nếu không có face region, return zero image
        if image.ndim == 3:
            return np.zeros((target_size, target_size, image.shape[2]), dtype=image.dtype)
        else:
            return np.zeros((target_size, target_size), dtype=image.dtype)
    
    x_min, y_min, x_max, y_max = bbox
    
    # 1. Thêm margin nhỏ (5%)
    margin = 0.05
    img_h, img_w = image.shape[:2]
    
    bbox_h = y_max - y_min
    bbox_w = x_max - x_min
    
    margin_h = int(bbox_h * margin)
    margin_w = int(bbox_w * margin)
    
    x_min = max(0, x_min - margin_w)
    y_min = max(0, y_min - margin_h)
    x_max = min(img_w, x_max + margin_w)
    y_max = min(img_h, y_max + margin_h)
    
    # 2. Make coordinates square to preserve aspect ratio
    # Calculate current crop size
    curr_h = y_max - y_min
    curr_w = x_max - x_min
    
    # Target square side length
    side_len = max(curr_h, curr_w)
    
    # Calculate center of current crop
    center_y = y_min + curr_h // 2
    center_x = x_min + curr_w // 2
    
    # Calculate new square coordinates (centered)
    # Note: These can be outside image boundaries (negative or > img_size)
    new_y_min = center_y - side_len // 2
    new_y_max = new_y_min + side_len
    new_x_min = center_x - side_len // 2
    new_x_max = new_x_min + side_len
    
    # 3. Handle Padding (Crop from source → Paste to squared patch)
    # Calculate intersection with image boundaries
    src_y_min = max(0, new_y_min)
    src_y_max = min(img_h, new_y_max)
    src_x_min = max(0, new_x_min)
    src_x_max = min(img_w, new_x_max)
    
    # Calculate where to paste in the result patch [side_len, side_len]
    dst_y_min = src_y_min - new_y_min
    dst_y_max = dst_y_min + (src_y_max - src_y_min)
    dst_x_min = src_x_min - new_x_min
    dst_x_max = dst_x_min + (src_x_max - src_x_min)
    
    # Create blank patch (black background)
    if image.ndim == 3:
        patch = np.zeros((side_len, side_len, image.shape[2]), dtype=image.dtype)
    else:
        patch = np.zeros((side_len, side_len), dtype=image.dtype)
    
    # Copy valid region
    # Check if we have a valid intersection region
    if src_y_max > src_y_min and src_x_max > src_x_min:
        if image.ndim == 3:
            patch[dst_y_min:dst_y_max, dst_x_min:dst_x_max, :] = \
                image[src_y_min:src_y_max, src_x_min:src_x_max, :]
        else:
            patch[dst_y_min:dst_y_max, dst_x_min:dst_x_max] = \
                image[src_y_min:src_y_max, src_x_min:src_x_max]
            
    # 4. Resize to target_size
    # Sử dụng INTER_LINEAR cho RGB/Normal, INTER_NEAREST cho mask để tránh artifact biên mask
    if image.dtype == np.uint8 or image.dtype == np.float32:
        interp = INTER_LINEAR
    else:
        interp = INTER_NEAREST
    
    resized = _cv2_resize(patch, (target_size, target_size), interpolation=interp)
    
    return resized


def process_single_camera(
    cam_dir: Path,
    mesh,
    output_rgb_dir: Path,
    output_normal_dir: Path,
    dataset_id: str,
    cam_id: str
) -> bool:
    """
    Process 1 camera view từ FaceVerse3D.
    
    Pipeline:
    1. Load RGB (env_light_00001.exr), Normal (local_normal.exr), Binary mask
    2. Tonemap RGB cho MediaPipe detection
    3. Detect face landmarks → compute alignment transform
    4. Apply alignment to RGB, Normal, Binary mask
    5. Re-detect face trên aligned image → get MediaPipe mask (margin=0)
    6. Combine masks: final_mask = binary_aligned * mediapipe_mask
    7. Apply final_mask to aligned RGB & Normal
    8. Save masked EXR files
    
    Args:
        cam_dir: Path to cam_XXXXX directory
        mesh: MediaPipe FaceMesh instance
        output_rgb_dir: Output directory for RGB EXR
        output_normal_dir: Output directory for Normal EXR
        dataset_id: Dataset identifier (e.g., "001_01")
        cam_id: Camera identifier (e.g., "00001")
        
    Returns:
        True if success, False otherwise
    """
    # Paths
    rgb_path = cam_dir / "env_light_00001.exr"
    normal_path = cam_dir / "local_normal.exr"
    binary_mask_path = cam_dir / "binary_mask.exr"
    
    # Validate paths
    if not all([rgb_path.exists(), normal_path.exists(), binary_mask_path.exists()]):
        LOGGER.warning(f"Missing files in {cam_dir.name}")
        return False
    
    # Step 1: Load EXR files
    rgb_exr = load_exr(rgb_path)
    normal_exr = load_exr(normal_path)
    binary_mask_exr = load_exr(binary_mask_path)
    
    if rgb_exr is None or normal_exr is None or binary_mask_exr is None:
        LOGGER.warning(f"Failed to load EXR files from {cam_dir.name}")
        return False
    
    # Binary mask: take first channel, convert to float [0, 1]
    binary_mask = binary_mask_exr[:, :, 0]
    binary_mask = np.clip(binary_mask, 0, 1)
    
    H, W = rgb_exr.shape[:2]
    
    # Step 2: Load RGB for MediaPipe với fallback strategy (giống file cũ)
    # Sử dụng read_image_for_landmarks để có fallback tốt hơn
    rgb_for_mp_bgr = read_image_for_landmarks(
        rgb_path,
        percentile_low=1.0,
        percentile_high=99.0,
        gamma=2.2
    )
    
    if rgb_for_mp_bgr is None:
        LOGGER.warning(f"Failed to load RGB for MediaPipe: {cam_dir.name}")
        return False
    
    # Apply binary mask TRƯỚC khi chạy MediaPipe (giống file cũ)
    # Điều này giúp loại bỏ background noise → MediaPipe detect tốt hơn
    if binary_mask.max() > 0:
        # Resize mask nếu cần (trường hợp mask size khác image size)
        if binary_mask.shape[:2] != rgb_for_mp_bgr.shape[:2]:
            binary_mask_resized = _cv2_resize(
                binary_mask, 
                (rgb_for_mp_bgr.shape[1], rgb_for_mp_bgr.shape[0]),
                interpolation=INTER_NEAREST
            )
        else:
            binary_mask_resized = binary_mask
        
        # Convert mask to uint8 [0, 255]
        mask_uint8 = (binary_mask_resized * 255).astype(np.uint8)
        
        # Apply mask: set background = 0 (black)
        if rgb_for_mp_bgr.ndim == 3:
            mask_3ch = mask_uint8[:, :, np.newaxis]
            rgb_for_mp_bgr = rgb_for_mp_bgr * (mask_3ch > 127).astype(np.uint8)
        else:
            rgb_for_mp_bgr = rgb_for_mp_bgr * (mask_uint8 > 127).astype(np.uint8)
    
    # Convert BGR → RGB cho MediaPipe
    rgb_for_mp = _cv2_cvtColor(rgb_for_mp_bgr, COLOR_BGR2RGB)
    
    # Step 3: MediaPipe face detection
    results = mesh.process(rgb_for_mp)
    if not results.multi_face_landmarks:
        LOGGER.warning(f"No face detected in {cam_dir.name}")
        return False
    
    landmarks = results.multi_face_landmarks[0].landmark
    
    # Convert landmarks to pixel coordinates
    landmarks_px = [(lm.x * W, lm.y * H) for lm in landmarks]
    
    # Step 4: Compute alignment transform
    M = get_face_alignment_transform(landmarks_px, (H, W))
    
    if M is None:
        LOGGER.warning(f"Failed to compute alignment for {cam_dir.name}")
        return False
    
    # Step 5: Apply alignment to RGB, Normal, Binary mask
    rgb_aligned = align_image(rgb_exr, M)
    normal_aligned = align_image(normal_exr, M)
    binary_aligned = align_image(binary_mask, M)
    
    # Clip binary mask sau alignment
    binary_aligned = np.clip(binary_aligned, 0, 1)
    
    # Step 6: Re-detect face trên aligned image để get MediaPipe mask
    # Tạo temporary EXR file để dùng read_image_for_landmarks (có fallback tốt hơn)
    with tempfile.NamedTemporaryFile(suffix='.exr', delete=False) as tmp_file:
        tmp_exr_path = Path(tmp_file.name)
        try:
            save_exr(tmp_exr_path, rgb_aligned)
            
            # Load với read_image_for_landmarks (có fallback)
            rgb_for_mp_aligned_bgr = read_image_for_landmarks(
                tmp_exr_path,
                percentile_low=1.0,
                percentile_high=99.0,
                gamma=2.2
            )
            
            if rgb_for_mp_aligned_bgr is not None:
                # Apply binary mask aligned trước khi chạy MediaPipe
                if binary_aligned.max() > 0:
                    if binary_aligned.shape[:2] != rgb_for_mp_aligned_bgr.shape[:2]:
                        binary_aligned_resized = _cv2_resize(
                            binary_aligned,
                            (rgb_for_mp_aligned_bgr.shape[1], rgb_for_mp_aligned_bgr.shape[0]),
                            interpolation=INTER_NEAREST
                        )
                    else:
                        binary_aligned_resized = binary_aligned
                    
                    mask_aligned_uint8 = (binary_aligned_resized * 255).astype(np.uint8)
                    if rgb_for_mp_aligned_bgr.ndim == 3:
                        mask_3ch = mask_aligned_uint8[:, :, np.newaxis]
                        rgb_for_mp_aligned_bgr = rgb_for_mp_aligned_bgr * (mask_3ch > 127).astype(np.uint8)
                    else:
                        rgb_for_mp_aligned_bgr = rgb_for_mp_aligned_bgr * (mask_aligned_uint8 > 127).astype(np.uint8)
                
                rgb_for_mp_aligned = _cv2_cvtColor(rgb_for_mp_aligned_bgr, COLOR_BGR2RGB)
                results_aligned = mesh.process(rgb_for_mp_aligned)
            else:
                results_aligned = None
        finally:
            # Cleanup temp file
            if tmp_exr_path.exists():
                tmp_exr_path.unlink()
    
    if results_aligned is None or not results_aligned.multi_face_landmarks:
        # Fallback: transform original polygon
        LOGGER.debug(f"Fallback to original landmarks for {cam_dir.name}")
        polygon = extract_face_polygon(landmarks, (H, W), margin=0.0)
        if polygon is not None:
            # Transform polygon với affine matrix
            ones = np.ones((polygon.shape[0], 1), dtype=np.float32)
            polygon_homo = np.hstack([polygon, ones])  # [N, 3]
            polygon_transformed = (M @ polygon_homo.T).T  # [N, 2]
            polygon = polygon_transformed.astype(np.int32)
        else:
            polygon = None
    else:
        landmarks_aligned = results_aligned.multi_face_landmarks[0].landmark
        polygon = extract_face_polygon(landmarks_aligned, (H, W), margin=0.0)
    
    if polygon is None:
        LOGGER.warning(f"Failed to extract face polygon for {cam_dir.name}")
        return False
    
    # Create MediaPipe mask (margin=0)
    mediapipe_mask = polygon_to_mask(polygon, (H, W))  # [H, W] uint8 {0, 1}
    
    # Step 7: Combine masks (dual mask strategy)
    # Binary mask: loại bỏ background từ rendering
    # MediaPipe mask: crop chỉ face region (margin=0)
    final_mask = (binary_aligned > 0.5).astype(np.float32) * mediapipe_mask.astype(np.float32)
    
    # Step 8: Apply final mask
    # Expand mask to 3 channels
    final_mask_3ch = final_mask[:, :, np.newaxis]  # [H, W, 1]
    
    rgb_masked = rgb_aligned * final_mask_3ch
    normal_masked = normal_aligned * final_mask_3ch
    
    # Step 9: Crop và resize về 200x200 (face ở trung tâm)
    # Sử dụng final_mask để crop face region
    rgb_cropped = crop_and_resize_to_200x200(rgb_masked, final_mask, target_size=200)
    normal_cropped = crop_and_resize_to_200x200(normal_masked, final_mask, target_size=200)
    
    # Step 10: Save EXR files
    # Step 10: Save EXR files
    output_filename = f"{dataset_id}_env_light_00001_{cam_id}"
    output_rgb_path = output_rgb_dir / f"{output_filename}.exr"
    output_normal_path = output_normal_dir / f"{output_filename}.exr"
    
    try:
        save_exr(output_rgb_path, rgb_cropped)
        save_exr(output_normal_path, normal_cropped)
        return True
    except Exception as e:
        LOGGER.error(f"Failed to save EXR for {cam_dir.name}: {e}")
        return False


def scan_faceverse_datasets(faceverse_dir: Path) -> List[Dict[str, Any]]:
    """
    Scan FaceVerse3D directory và list all datasets + cameras.
    
    Args:
        faceverse_dir: Path to FaceVerse3D directory
        
    Returns:
        List of dicts: {
            'dataset_id': '001_01',
            'person_id': '001',
            'cam_dirs': [Path, Path, ...]
        }
    """
    datasets = []
    
    for dataset_dir in sorted(faceverse_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue
        
        dataset_id = dataset_dir.name
        
        # Parse person_id từ dataset_id (e.g., "001_01" → "001")
        parts = dataset_id.split('_')
        if len(parts) < 2:
            continue
        
        person_id = parts[0]
        
        # Tìm tất cả cam_XXXXX directories
        cam_dirs = sorted([d for d in dataset_dir.iterdir() 
                          if d.is_dir() and d.name.startswith('cam_')])
        
        if not cam_dirs:
            continue
        
        datasets.append({
            'dataset_id': dataset_id,
            'person_id': person_id,
            'cam_dirs': cam_dirs
        })
    
    LOGGER.info(f"Found {len(datasets)} datasets with {sum(len(d['cam_dirs']) for d in datasets)} cameras")
    return datasets


def split_datasets_by_person(
    datasets: List[Dict[str, Any]], 
    train_ratio: float = 0.7,
    valid_ratio: float = 0.15,
    random_seed: int = 42
) -> Dict[str, List[str]]:
    """
    Split datasets theo person_id (70/15/15).
    
    Đảm bảo:
    - Cùng 1 person_id chỉ xuất hiện ở 1 split (train/valid/test)
    - Tất cả datasets của 1 person đều vào cùng 1 split
    
    Args:
        datasets: List of dataset dicts
        train_ratio: Tỉ lệ train (default: 0.7)
        valid_ratio: Tỉ lệ valid (default: 0.15)
        random_seed: Random seed cho reproducibility
        
    Returns:
        Dict: {
            'train': ['001_01', '001_02', ...],
            'valid': ['002_01', '002_02', ...],
            'test': ['003_01', '003_02', ...]
        }
    """
    # Group datasets by person_id
    person_to_datasets = {}
    for dataset in datasets:
        person_id = dataset['person_id']
        dataset_id = dataset['dataset_id']
        if person_id not in person_to_datasets:
            person_to_datasets[person_id] = []
        person_to_datasets[person_id].append(dataset_id)
    
    # Sort person_ids để đảm bảo reproducibility
    person_ids = sorted(person_to_datasets.keys())
    
    # Shuffle person_ids với seed cố định
    np.random.seed(random_seed)
    np.random.shuffle(person_ids)
    
    # Calculate split sizes
    n_persons = len(person_ids)
    n_train = int(n_persons * train_ratio)
    n_valid = int(n_persons * valid_ratio)
    
    # Split person_ids
    train_persons = person_ids[:n_train]
    valid_persons = person_ids[n_train:n_train + n_valid]
    test_persons = person_ids[n_train + n_valid:]
    
    # Collect dataset_ids cho mỗi split
    train_datasets = []
    valid_datasets = []
    test_datasets = []
    
    for person_id in train_persons:
        train_datasets.extend(person_to_datasets[person_id])
    
    for person_id in valid_persons:
        valid_datasets.extend(person_to_datasets[person_id])
    
    for person_id in test_persons:
        test_datasets.extend(person_to_datasets[person_id])
    
    LOGGER.info(f"Split by person: {len(train_persons)} train, {len(valid_persons)} valid, {len(test_persons)} test")
    LOGGER.info(f"Split by dataset: {len(train_datasets)} train, {len(valid_datasets)} valid, {len(test_datasets)} test")
    
    return {
        'train': sorted(train_datasets),
        'valid': sorted(valid_datasets),
        'test': sorted(test_datasets)
    }


def process_datasets(
    datasets: List[Dict[str, Any]],
    split_dict: Dict[str, List[str]],
    output_dir: Path,
    mesh
):
    """
    Process tất cả datasets và save vào train/valid/test.
    
    Args:
        datasets: List of dataset dicts
        split_dict: Dict mapping split → dataset_ids
        output_dir: Output directory
        mesh: MediaPipe FaceMesh instance
    """
    # Create output directories
    for split in ['train', 'valid', 'test']:
        (output_dir / split / 'rgb').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'normal_maps').mkdir(parents=True, exist_ok=True)
    
    # Create mapping dataset_id → split
    dataset_to_split = {}
    for split, dataset_ids in split_dict.items():
        for dataset_id in dataset_ids:
            dataset_to_split[dataset_id] = split
    
    # Statistics
    stats = {
        'train': {'total': 0, 'success': 0},
        'valid': {'total': 0, 'success': 0},
        'test': {'total': 0, 'success': 0}
    }
    
    # Process each dataset
    for dataset in datasets:
        dataset_id = dataset['dataset_id']
        cam_dirs = dataset['cam_dirs']
        
        split = dataset_to_split.get(dataset_id)
        if split is None:
            continue
        
        output_rgb_dir = output_dir / split / 'rgb'
        output_normal_dir = output_dir / split / 'normal_maps'
        
        # Process each camera
        for cam_dir in cam_dirs:
            cam_id = cam_dir.name.replace('cam_', '')  # "00001"
            
            stats[split]['total'] += 1
            
            success = process_single_camera(
                cam_dir=cam_dir,
                mesh=mesh,
                output_rgb_dir=output_rgb_dir,
                output_normal_dir=output_normal_dir,
                dataset_id=dataset_id,
                cam_id=cam_id
            )
            
            if success:
                stats[split]['success'] += 1
                LOGGER.debug(f"[{split}] Processed {dataset_id}_{cam_id}")
        
        LOGGER.info(f"[{split}] Processed dataset {dataset_id}: "
                   f"{stats[split]['success']}/{stats[split]['total']} cameras")
    
    # Print final statistics
    LOGGER.info("\n" + "="*60)
    LOGGER.info("FINAL STATISTICS")
    LOGGER.info("="*60)
    for split in ['train', 'valid', 'test']:
        total = stats[split]['total']
        success = stats[split]['success']
        rate = success / total * 100 if total > 0 else 0
        LOGGER.info(f"{split.upper()}: {success}/{total} cameras ({rate:.1f}%)")


def main():
    """
    Main pipeline:
    1. Scan FaceVerse3D directory
    2. Split datasets by person_id (70/15/15)
    3. Process each camera view với face alignment + dual mask
    4. Save person_id_split.json
    """
    parser = argparse.ArgumentParser(
        description="Prepare dataset_04 from FaceVerse3D with face alignment"
    )
    parser.add_argument(
        '--faceverse_dir',
        type=Path,
        default=Path('FaceVerse3D'),
        help='Path to FaceVerse3D directory'
    )
    parser.add_argument(
        '--output_dir',
        type=Path,
        default=Path('regconize_dataset_00'),
        help='Output directory for processed dataset'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.7,
        help='Train split ratio (default: 0.7)'
    )
    parser.add_argument(
        '--valid_ratio',
        type=float,
        default=0.15,
        help='Valid split ratio (default: 0.15)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable debug logging'
    )
    
    args = parser.parse_args()
    
    # Configure logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
    )
    
    # Validate inputs
    if not args.faceverse_dir.exists():
        LOGGER.error(f"FaceVerse3D directory not found: {args.faceverse_dir}")
        return
    
    if not HAS_OPENEXR:
        LOGGER.error("OpenEXR is required but not installed")
        return
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Scan FaceVerse3D
    LOGGER.info("Scanning FaceVerse3D directory...")
    datasets = scan_faceverse_datasets(args.faceverse_dir)
    
    if not datasets:
        LOGGER.error("No datasets found in FaceVerse3D")
        return
    
    # Step 2: Split by person_id
    LOGGER.info("Splitting datasets by person_id...")
    split_dict = split_datasets_by_person(
        datasets,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        random_seed=args.seed
    )
    
    # Step 3: Process all datasets với MediaPipe
    LOGGER.info("Processing datasets with face alignment...")
    
    with build_face_mesh(
        max_num_faces=1,
        refine_landmarks=False,
        static_image_mode=True,
        min_detection_confidence=0.5
    ) as mesh:
        process_datasets(
            datasets=datasets,
            split_dict=split_dict,
            output_dir=args.output_dir,
            mesh=mesh
        )
    
    # Step 4: Save person_id_split.json
    split_json_path = args.output_dir / 'person_id_split.json'
    with open(split_json_path, 'w') as f:
        json.dump(split_dict, f, indent=2)
    
    LOGGER.info(f"\nSaved split info to: {split_json_path}")
    LOGGER.info(f"Dataset preparation complete: {args.output_dir}")


if __name__ == '__main__':
    main()

