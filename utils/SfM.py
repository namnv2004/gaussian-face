#!/usr/bin/env python3
"""
COLMAP Structure-from-Motion Pipeline for Gaussian Splatting.
Tối ưu: Không copy PNG, output sparse trực tiếp vào input folder.
"""

import sys
import argparse
from pathlib import Path
from PIL import Image

try:
    import pycolmap as pc
except ImportError:
    print("ERROR: Cần cài đặt pycolmap (pip install pycolmap)")
    sys.exit(1)


def validate_input(input_path: Path) -> Path:
    """Validate và trả về images directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"Không tồn tại: {input_path}")
    
    images_dir = input_path / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy {images_dir}")
    
    # Tìm PNG hoặc JPG cho COLMAP
    image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg"))
    if not image_files:
        raise FileNotFoundError(f"Không có ảnh PNG/JPG trong {images_dir}")
    
    print(f"Found {len(image_files)} images")
    return images_dir


def auto_camera_params(images_dir: Path, camera_model: str) -> str:
    """Auto-detect camera params từ ảnh đầu tiên."""
    first_image = next(images_dir.glob("*.png"), None) or next(images_dir.glob("*.jpg"))
    width, height = Image.open(first_image).size
    
    focal = width  # FOV ~53 degrees
    cx, cy = width / 2.0, height / 2.0
    
    if camera_model == "SIMPLE_PINHOLE":
        params = f"{focal},{cx},{cy}"
    else:
        params = f"{focal},{focal},{cx},{cy}"
    
    print(f"Resolution: {width}x{height}, Camera params: {params}")
    return params


def run_sfm(args):
    """
    Chạy COLMAP SfM pipeline: import → extract → match → mapping.
    Output sparse/ trực tiếp vào input folder (không copy).
    """
    import shutil
    
    input_path = Path(args.input).resolve()
    images_dir = validate_input(input_path)
    
    # Output sparse trực tiếp vào input folder
    database_path = input_path / "database.db"
    sparse_base = input_path / "sparse"
    sparse_dir = sparse_base / "0"
    
    # Xóa sparse cũ nếu có
    if sparse_base.exists():
        shutil.rmtree(sparse_base)
    if database_path.exists():
        database_path.unlink()
    
    sparse_base.mkdir(parents=True, exist_ok=True)
    
    # Tạo empty database
    db = pc.Database(str(database_path))
    db.close()
    
    print("\n" + "=" * 50)
    print("COLMAP SfM Pipeline (Optimized)")
    print("=" * 50)
    print(f"Input:  {input_path}")
    print(f"Output: {sparse_base}")
    print(f"Camera: {args.camera_model}, GPU: {args.use_gpu}")
    print("=" * 50 + "\n")
    
    # Get camera params
    camera_params = args.camera_params or auto_camera_params(images_dir, args.camera_model)
    
    # [1/4] Import images
    print("[1/4] Importing images...")
    ir_opts = pc.ImageReaderOptions()
    ir_opts.camera_model = args.camera_model
    ir_opts.camera_params = camera_params
    pc.import_images(
        database_path=str(database_path),
        image_path=str(images_dir),
        camera_mode=pc.CameraMode.SINGLE,
        options=ir_opts
    )
    
    # [2/4] Extract SIFT features
    print("[2/4] Extracting SIFT features...")
    sift_opts = pc.SiftExtractionOptions()
    sift_opts.use_gpu = args.use_gpu
    pc.extract_features(
        database_path=str(database_path),
        image_path=str(images_dir),
        sift_options=sift_opts
    )
    
    # [3/4] Match features
    print("[3/4] Matching features...")
    match_opts = pc.SiftMatchingOptions()
    match_opts.use_gpu = args.use_gpu
    pc.match_exhaustive(
        database_path=str(database_path),
        sift_options=match_opts
    )
    
    # [4/4] Incremental mapping
    print("[4/4] Running incremental mapping...")
    pc.incremental_mapping(
        database_path=str(database_path),
        image_path=str(images_dir),
        output_path=str(sparse_base),
        options=pc.IncrementalPipelineOptions()
    )
    
    # Verify output
    required = ["cameras.bin", "images.bin", "points3D.bin"]
    for fname in required:
        if not (sparse_dir / fname).exists():
            raise FileNotFoundError(f"Missing {fname} in {sparse_dir}")
    
    print(f"\n✓ SfM completed! Output: {sparse_dir}")


def main():
    parser = argparse.ArgumentParser(description="COLMAP SfM for Gaussian Splatting")
    parser.add_argument("--input", required=True, help="Thư mục chứa images/ (PNG/JPG)")
    parser.add_argument("--camera_model", default="PINHOLE", choices=["PINHOLE", "SIMPLE_PINHOLE"])
    parser.add_argument("--camera_params", help="'fx,fy,cx,cy' hoặc 'f,cx,cy' (auto-detect nếu không có)")
    parser.add_argument("--use_gpu", action="store_true", help="Dùng GPU cho SIFT")
    
    try:
        run_sfm(parser.parse_args())
    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
