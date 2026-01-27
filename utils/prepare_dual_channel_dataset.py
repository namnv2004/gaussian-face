"""
Script tạo dataset regconize_dataset_07 từ FaceVerse3D và output cho Dual-Channel ArcFace training.

Quy trình:
1. Scan tất cả datasets trong output/
2. Load RGB EXR gốc từ FaceVerse3D/{dataset_id}/cam_XXXXX/env_light_00001.exr
3. Load face mask từ output/{dataset_id}/env_light_00001/face_masks/cam_XXXXX.png
4. Load normal map từ output/{dataset_id}/env_light_00001/sfm_mediapipe/train/ours_15000/vis/normal_local_XXXXX.exr
5. Crop face từ RGB và normal map với face mask
6. Chia train/valid/test theo tỉ lệ 70/15/15 (theo dataset)
7. Lưu vào cấu trúc mới: {output_dir}/{dataset_name}/{split}/rgb/ và {output_dir}/{dataset_name}/{split}/normal_maps/
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

# Thêm project root vào sys.path để import utils
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import cv2
import numpy as np

# Type casting for cv2 (pylint doesn't recognize cv2 members)
cv2 = cast(Any, cv2)
_cv2_imread = getattr(cv2, "imread")
_cv2_resize = getattr(cv2, "resize")
INTER_LINEAR = getattr(cv2, "INTER_LINEAR")
IMREAD_GRAYSCALE = getattr(cv2, "IMREAD_GRAYSCALE")

try:
    import OpenEXR
    import Imath
    HAS_OPENEXR = True
except ImportError:
    HAS_OPENEXR = False
    print("Warning: OpenEXR not available")

LOGGER = logging.getLogger(__name__)


def load_exr(exr_path: Path) -> Optional[np.ndarray]:
    """Load EXR file và trả về numpy array [H, W, 3] với values float32."""
    if not HAS_OPENEXR:
        return None
    
    try:
        exr_file = OpenEXR.InputFile(str(exr_path))
        header = exr_file.header()
        dw = header['dataWindow']
        width = dw.max.x - dw.min.x + 1
        height = dw.max.y - dw.min.y + 1
        
        FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
        r_str = exr_file.channel('R', FLOAT)
        g_str = exr_file.channel('G', FLOAT)
        b_str = exr_file.channel('B', FLOAT)
        
        r = np.frombuffer(r_str, dtype=np.float32).reshape((height, width))
        g = np.frombuffer(g_str, dtype=np.float32).reshape((height, width))
        b = np.frombuffer(b_str, dtype=np.float32).reshape((height, width))
        
        rgb = np.stack([r, g, b], axis=2)  # [H, W, 3]
        exr_file.close()
        return rgb
    except (IOError, ValueError, AttributeError) as e:
        LOGGER.error("Failed to load EXR %s: %s", exr_path, e)
        return None


def save_exr(exr_path: Path, normal_map: np.ndarray):
    """Save normal map array [H, W, 3] to EXR file."""
    if not HAS_OPENEXR:
        raise ImportError("OpenEXR is required to save EXR files")
    
    height, width = normal_map.shape[:2]
    header = OpenEXR.Header(width, height)
    header['channels'] = {'R': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
                          'G': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)),
                          'B': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))}
    
    r = normal_map[:, :, 0].astype(np.float32).tobytes()
    g = normal_map[:, :, 1].astype(np.float32).tobytes()
    b = normal_map[:, :, 2].astype(np.float32).tobytes()
    
    exr_file = OpenEXR.OutputFile(str(exr_path), header)
    exr_file.writePixels({'R': r, 'G': g, 'B': b})
    exr_file.close()


def load_face_mask_from_png(mask_path: Path) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    Load face mask từ PNG file và tính bounding box.
    
    Args:
        mask_path: Đường dẫn file face mask PNG
    
    Returns:
        (mask, bbox) hoặc None nếu không load được
        mask: binary mask [H, W] (1 = face, 0 = background), dtype float32
        bbox: (x, y, w, h) bounding box của face region
    """
    if not mask_path.exists():
        return None
    
    try:
        # Load mask PNG (grayscale)
        mask = _cv2_imread(str(mask_path), IMREAD_GRAYSCALE)
        if mask is None:
            LOGGER.warning("Failed to load face mask %s", mask_path)
            return None
        
        # Normalize mask về 0-1 range
        mask = mask.astype(np.float32) / 255.0
        
        # Tính bounding box từ mask
        coords = np.where(mask > 0.5)  # Threshold để tìm face region
        if len(coords[0]) == 0:
            LOGGER.warning("Empty face mask in %s", mask_path)
            return None
        
        y_min = int(np.min(coords[0]))
        y_max = int(np.max(coords[0]))
        x_min = int(np.min(coords[1]))
        x_max = int(np.max(coords[1]))
        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        
        return (mask, bbox)
    except Exception as e:
        LOGGER.error("Error loading face mask %s: %s", mask_path, e)
        return None


def crop_face_region_with_mask(
    image: np.ndarray, 
    mask: np.ndarray, 
    bbox: Tuple[int, int, int, int]
) -> np.ndarray:
    """
    Crop face region từ image theo bounding box và apply mask.
    Chỉ giữ phần face (theo mask), background = 0.
    
    Args:
        image: Image array [H, W, C]
        mask: Binary mask [H, W] (1 = face, 0 = background)
        bbox: (x, y, w, h) bounding box
    
    Returns:
        Cropped image với mask applied (background = 0)
    """
    x, y, w, h = bbox
    h_img, w_img = image.shape[:2]
    
    # Clip bbox về trong image bounds
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = min(w, w_img - x)
    h = min(h, h_img - y)
    
    # Crop image
    image_crop = image[y:y+h, x:x+w]
    
    # Crop mask tương ứng
    mask_crop = mask[y:y+h, x:x+w]
    
    # Apply mask: nếu image có 3 channels, expand mask
    if image.ndim == 3:
        mask_crop = mask_crop[:, :, np.newaxis]  # [H, W, 1]
    
    # Set background = 0
    image_crop = image_crop * mask_crop
    
    return image_crop


def pad_to_200x200(image: np.ndarray) -> np.ndarray:
    """
    Thêm border đen xung quanh image để đạt kích thước 200x200.
    Không resize, chỉ thêm padding.
    
    Args:
        image: Image array [H, W, C] hoặc [H, W]
    
    Returns:
        Padded image [200, 200, C] hoặc [200, 200]
    """
    h, w = image.shape[:2]
    
    # Nếu image lớn hơn 200x200, resize xuống trước
    if h > 200 or w > 200:
        # Tính scale factor để fit vào 200x200
        scale = min(200.0 / h, 200.0 / w)
        new_h = int(h * scale)
        new_w = int(w * scale)
        image = _cv2_resize(image, (new_w, new_h), interpolation=INTER_LINEAR)
        h, w = image.shape[:2]
    
    # Tính padding cần thiết
    pad_h = 200 - h
    pad_w = 200 - w
    
    # Padding: top, bottom, left, right
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    
    # Thêm padding đen (0)
    if image.ndim == 3:
        # Image có channels [H, W, C]
        padded = np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), 
                       mode='constant', constant_values=0)
    else:
        # Image grayscale [H, W]
        padded = np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right)), 
                       mode='constant', constant_values=0)
    
    return padded


def scan_datasets(output_dir: Path, faceverse_dir: Path) -> List[Dict]:
    """
    Scan tất cả datasets trong output/ và trả về list datasets với paths.
    RGB EXR được lấy từ FaceVerse3D gốc, face mask và normal map từ output.
    
    Args:
        output_dir: Thư mục output chứa datasets đã xử lý
        faceverse_dir: Thư mục FaceVerse3D chứa RGB EXR gốc
    
    Returns:
        List of dicts: {
            'dataset_id': '001_01',
            'env_id': 'env_light_00001',
            'faceverse_rgb_dir': Path,  # FaceVerse3D/{dataset_id}/cam_XXXXX/
            'face_mask_dir': Path,      # output/{dataset_id}/{env_id}/face_masks/
            'normal_dir': Path,         # output/{dataset_id}/{env_id}/sfm_mediapipe/train/ours_15000/vis/
            'images': List[Path]        # RGB EXR paths từ FaceVerse3D
        }
    """
    datasets = []
    output_dir = Path(output_dir)
    faceverse_dir = Path(faceverse_dir)
    
    for dataset_dir in sorted(output_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue
        
        dataset_id = dataset_dir.name
        
        # Tìm env_light directories
        for env_dir in sorted(dataset_dir.iterdir()):
            if not env_dir.is_dir() or not env_dir.name.startswith('env_light_'):
                continue
            
            env_id = env_dir.name
            
            # Face mask directory
            face_mask_dir = env_dir / "face_masks"
            if not face_mask_dir.exists():
                continue
            
            # Normal maps từ sfm_mediapipe/train/ours_15000/vis/
            normal_dir = env_dir / "sfm_mediapipe" / "train" / "ours_15000" / "vis"
            if not normal_dir.exists():
                continue
            
            # RGB EXR gốc từ FaceVerse3D
            faceverse_dataset_dir = faceverse_dir / dataset_id
            if not faceverse_dataset_dir.exists():
                LOGGER.warning("FaceVerse3D dataset not found: %s", faceverse_dataset_dir)
                continue
            
            # Tìm tất cả camera folders trong FaceVerse3D
            cam_folders = sorted([d for d in faceverse_dataset_dir.iterdir() 
                                 if d.is_dir() and d.name.startswith("cam_")])
            if not cam_folders:
                continue
            
            # Lấy RGB EXR từ mỗi camera folder
            rgb_images = []
            for cam_folder in cam_folders:
                cam_name = cam_folder.name  # cam_00001
                rgb_exr = cam_folder / f"{env_id}.exr"  # env_light_00001.exr
                if rgb_exr.exists():
                    rgb_images.append(rgb_exr)
            
            if not rgb_images:
                continue
            
            datasets.append({
                'dataset_id': dataset_id,
                'env_id': env_id,
                'faceverse_rgb_dir': faceverse_dataset_dir,  # Base dir để tìm cam folders
                'face_mask_dir': face_mask_dir,
                'normal_dir': normal_dir,
                'images': rgb_images  # List of RGB EXR paths từ FaceVerse3D
            })
    
    return datasets


def match_rgb_normal_facemask(rgb_path: Path, normal_dir: Path, face_mask_dir: Path) -> Optional[Tuple[Path, Path]]:
    """
    Match RGB image với normal map và face mask tương ứng.
    
    RGB path: FaceVerse3D/{dataset_id}/cam_00001/env_light_00001.exr
    -> cam_name: cam_00001 (từ parent folder)
    -> normal_local_00000.exr (0-based index)
    -> face mask: cam_00001.png
    
    Args:
        rgb_path: Đường dẫn RGB EXR từ FaceVerse3D
        normal_dir: Thư mục chứa normal maps
        face_mask_dir: Thư mục chứa face masks
    
    Returns:
        (normal_path, face_mask_path) hoặc None nếu không match được
    """
    # Extract cam name từ parent folder: cam_00001
    cam_name = rgb_path.parent.name  # cam_00001
    cam_num_str = cam_name.replace('cam_', '')  # 00001
    
    # Convert sang 0-based index: cam_00001 (1) -> 00000 (0)
    try:
        cam_index = int(cam_num_str) - 1
        if cam_index < 0:
            return None
        # Format lại với zero-padding
        normal_index = f"{cam_index:05d}"  # 0 -> 00000, 9 -> 00009
    except ValueError:
        return None
    
    # Tìm normal_local_{normal_index}.exr
    normal_path = normal_dir / f"normal_local_{normal_index}.exr"
    if not normal_path.exists():
        return None
    
    # Tìm face mask: cam_00001.png
    face_mask_path = face_mask_dir / f"{cam_name}.png"
    if not face_mask_path.exists():
        return None
    
    return (normal_path, face_mask_path)


def process_dataset(
    dataset_info: Dict,
    output_base: Path,
    split: str,
    stats: Dict
):
    """
    Process một dataset: load RGB EXR từ FaceVerse3D, face mask và normal map từ output,
    crop face region và lưu vào split folder.
    
    Args:
        dataset_info: Dict chứa thông tin dataset
        output_base: Base output directory (sẽ tạo {output_base}/{split}/rgb và normal_maps)
        split: 'train', 'valid', hoặc 'test'
        stats: Dict để track statistics
    """
    dataset_id = dataset_info['dataset_id']
    env_id = dataset_info['env_id']
    rgb_images = dataset_info['images']
    normal_dir = dataset_info['normal_dir']
    face_mask_dir = dataset_info['face_mask_dir']
    
    # Tạo output directories
    rgb_output_dir = output_base / split / "rgb"
    normal_output_dir = output_base / split / "normal_maps"
    rgb_output_dir.mkdir(parents=True, exist_ok=True)
    normal_output_dir.mkdir(parents=True, exist_ok=True)
    
    processed = 0
    skipped = 0
    
    for rgb_path in rgb_images:
        # Match normal map và face mask
        match_result = match_rgb_normal_facemask(rgb_path, normal_dir, face_mask_dir)
        if match_result is None:
            LOGGER.warning("No matching normal map or face mask for %s", rgb_path.name)
            skipped += 1
            continue
        
        normal_path, face_mask_path = match_result
        
        # Load face mask từ PNG
        mask_result = load_face_mask_from_png(face_mask_path)
        if mask_result is None:
            LOGGER.warning("Failed to load face mask %s", face_mask_path.name)
            skipped += 1
            continue
        
        face_mask, bbox = mask_result
        
        # Load RGB image (EXR) từ FaceVerse3D
        rgb_img = load_exr(rgb_path)
        if rgb_img is None:
            LOGGER.warning("Failed to load RGB EXR %s", rgb_path.name)
            skipped += 1
            continue
        
        # Load normal map từ vis/
        normal_map = load_exr(normal_path)
        if normal_map is None:
            LOGGER.warning("Failed to load normal map %s", normal_path.name)
            skipped += 1
            continue
        
        # Verify dimensions match
        if rgb_img.shape[:2] != normal_map.shape[:2] or rgb_img.shape[:2] != face_mask.shape[:2]:
            LOGGER.warning("Size mismatch: RGB %s vs Normal %s vs Mask %s", 
                          rgb_img.shape[:2], normal_map.shape[:2], face_mask.shape[:2])
            skipped += 1
            continue
        
        # Crop face regions với mask (chỉ giữ phần face, background = 0)
        rgb_crop = crop_face_region_with_mask(rgb_img, face_mask, bbox)
        normal_crop = crop_face_region_with_mask(normal_map, face_mask, bbox)
        
        # Thêm border đen để đạt 200x200 (không resize)
        rgb_crop = pad_to_200x200(rgb_crop)
        normal_crop = pad_to_200x200(normal_crop)

        # Generate output filename: {dataset_id}_{env_id}_{cam_id}
        cam_name = rgb_path.parent.name  # cam_00001
        cam_id = cam_name.replace('cam_', '')  # 00001
        output_name = f"{dataset_id}_{env_id}_{cam_id}"
        
        # Save RGB crop (EXR) - giữ nguyên HDR format
        rgb_output_path = rgb_output_dir / f"{output_name}.exr"
        save_exr(rgb_output_path, rgb_crop)
        
        # Save normal map crop (EXR)
        normal_output_path = normal_output_dir / f"{output_name}.exr"
        save_exr(normal_output_path, normal_crop)
        
        processed += 1
    
    stats[split]['processed'] += processed
    stats[split]['skipped'] += skipped
    LOGGER.info("Dataset %s/%s: %d processed, %d skipped", dataset_id, env_id, processed, skipped)


def split_datasets(datasets: List[Dict], train_ratio: float = 0.7, valid_ratio: float = 0.15) -> Dict[str, List[Dict]]:
    """
    Chia datasets thành train/valid/test theo User ID (dataset_id) để đảm bảo disjoint.
    Tất cả environments của cùng 1 user sẽ nằm chung trong 1 split.
    
    Args:
        datasets: List of dataset info dicts
        train_ratio: Tỉ lệ train (default 0.7)
        valid_ratio: Tỉ lệ valid (default 0.15)
    
    Returns:
        Dict với keys 'train', 'valid', 'test'
    """
    # Group by dataset_id (User ID)
    user_datasets = {}
    for ds in datasets:
        # Assumes dataset_id format is XXX_YY where XXX is person ID
        uid = ds['dataset_id'].split('_')[0]
        if uid not in user_datasets:
            user_datasets[uid] = []
        user_datasets[uid].append(ds)
    
    unique_users = sorted(list(user_datasets.keys()))
    total_users = len(unique_users)
    
    n_train = int(total_users * train_ratio)
    n_valid = int(total_users * valid_ratio)
    n_test = total_users - n_train - n_valid
    
    # Shuffle users
    import random
    random.seed(42)
    random.shuffle(unique_users)
    
    train_users = unique_users[:n_train]
    valid_users = unique_users[n_train:n_train+n_valid]
    test_users = unique_users[n_train+n_valid:]
    
    splits = {
        'train': [],
        'valid': [],
        'test': []
    }
    
    for uid in train_users:
        splits['train'].extend(user_datasets[uid])
        
    for uid in valid_users:
        splits['valid'].extend(user_datasets[uid])
        
    for uid in test_users:
        splits['test'].extend(user_datasets[uid])
    
    LOGGER.info("Split by User ID: %d train, %d valid, %d test users", 
                len(train_users), len(valid_users), len(test_users))
    LOGGER.info("Total Datasets: %d train, %d valid, %d test", 
                len(splits['train']), len(splits['valid']), len(splits['test']))
                
    return splits


def main():
    parser = argparse.ArgumentParser(
        description="Tạo dataset regconize_dataset_07 từ FaceVerse3D và output cho Dual-Channel ArcFace training"
    )
    parser.add_argument(
        "--input_dir", 
        type=Path, 
        required=True, 
        help="Input directory (output/ từ Gaussian 2D, chứa face_masks và vis/)"
    )
    parser.add_argument(
        "--faceverse_dir", 
        type=Path, 
        required=True, 
        help="Thư mục FaceVerse3D chứa RGB EXR gốc"
    )
    parser.add_argument(
        "--output_dir", 
        type=Path, 
        required=True, 
        help="Output directory cho dataset mới"
    )
    parser.add_argument(
        "--dataset_name", 
        type=str, 
        default="regconize_dataset_07", 
        help="Tên dataset output (default: regconize_dataset_07)"
    )
    parser.add_argument(
        "--train_ratio", 
        type=float, 
        default=0.7, 
        help="Tỉ lệ train (default: 0.7)"
    )
    parser.add_argument(
        "--valid_ratio", 
        type=float, 
        default=0.15, 
        help="Tỉ lệ valid (default: 0.15)"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true", 
        help="Enable debug logging"
    )
    args = parser.parse_args()
    
    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    
    input_dir = Path(args.input_dir)
    faceverse_dir = Path(args.faceverse_dir)
    output_dir = Path(args.output_dir) / args.dataset_name
    
    if not input_dir.exists():
        parser.error(f"Input directory not found: {input_dir}")
    
    if not faceverse_dir.exists():
        parser.error(f"FaceVerse3D directory not found: {faceverse_dir}")
    
    # Scan datasets
    LOGGER.info("Scanning datasets in %s...", input_dir)
    datasets = scan_datasets(input_dir, faceverse_dir)
    LOGGER.info("Found %d datasets", len(datasets))
    
    if not datasets:
        LOGGER.error("No datasets found!")
        return
    
    # Split datasets
    dataset_splits = split_datasets(datasets, args.train_ratio, args.valid_ratio)
    
    # Statistics
    stats = {
        'train': {'processed': 0, 'skipped': 0},
        'valid': {'processed': 0, 'skipped': 0},
        'test': {'processed': 0, 'skipped': 0}
    }
    
    # Process each split (không cần MediaPipe nữa)
    for split_name, split_data in dataset_splits.items():
        LOGGER.info("\nProcessing %s split (%d datasets)...", split_name, len(split_data))
        for dataset_info in split_data:
            process_dataset(dataset_info, output_dir, split_name, stats)

    # Save person_id_split.json
    person_id_split = {
        'train': sorted(list(set(d['dataset_id'] for d in dataset_splits['train']))),
        'valid': sorted(list(set(d['dataset_id'] for d in dataset_splits['valid']))),
        'test': sorted(list(set(d['dataset_id'] for d in dataset_splits['test'])))
    }
    
    import json
    split_json_path = output_dir / "person_id_split.json"
    with open(split_json_path, 'w') as f:
        json.dump(person_id_split, f, indent=2)
    LOGGER.info("Saved person_id_split.json to %s", split_json_path)
    
    # Print summary
    LOGGER.info("\n%s", "=" * 50)
    LOGGER.info("Summary:")
    LOGGER.info("=" * 50)
    for split_name in ['train', 'valid', 'test']:
        s = stats[split_name]
        total = s['processed'] + s['skipped']
        LOGGER.info("%s: %d processed, %d skipped (total: %d)", split_name, s['processed'], s['skipped'], total)
    LOGGER.info("=" * 50)
    LOGGER.info("Output saved to: %s", output_dir)


if __name__ == "__main__":
    main()

