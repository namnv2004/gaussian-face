#!/usr/bin/env python3
"""
Tạo file .ply từ depth maps và binary masks.
"""

import os
import sys
import numpy as np
from pathlib import Path

# Import từ utils
from utils.depth_to_pointcloud import create_pointcloud_from_depth

# Import plyfile để lưu PLY
from plyfile import PlyData, PlyElement


def storePly(path, xyz, rgb):
    """
    Lưu point cloud ra file PLY.
    
    Args:
        path: Đường dẫn file output
        xyz: [N, 3] array chứa tọa độ points
        rgb: [N, 3] array chứa màu RGB (0-255)
    """
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)
    
    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))
    
    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def main():
    dataset_id = "001_01"
    config_path = f"FaceVerse3D/{dataset_id}/cams.config"
    base_path = f"FaceVerse3D/{dataset_id}/"
    output_ply = "sample_point_cloud.ply"  # Tên chung để dùng cho mọi dataset
    
    print("=" * 60)
    print("Creating point cloud from depth maps")
    print("=" * 60)
    print(f"Dataset: {dataset_id}")
    print(f"Config path: {config_path}")
    print(f"Base path: {base_path}")
    print(f"Output PLY: {output_ply}")
    print()
    
    # Kiểm tra paths
    if not os.path.exists(config_path):
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)
    
    if not os.path.exists(base_path):
        print(f"ERROR: Base path not found: {base_path}")
        sys.exit(1)
    
    try:
        # Tạo point cloud từ 1 depth map (camera đầu tiên)
        print("Creating point cloud from single depth map...")
        point_cloud = create_pointcloud_from_depth(
            config_path=config_path,
            base_path=base_path,
            camera_name=None,  # None = dùng camera đầu tiên
            fx=1067.0,
            fy=1067.0,
            downsample=2,
            filter_outliers=True,
            min_depth_percentile=2.0,  # Percentile filtering
            max_depth_percentile=98.0,
            remove_front_outliers=False,  # Tắt front outlier filtering để trở về 14,460 điểm
            protect_center_region=True,
            center_region_ratio=0.5,
        )
        
        print()
        print("=" * 60)
        print("Point cloud created successfully!")
        print("=" * 60)
        print(f"Total points: {point_cloud.points.shape[0]:,}")
        print(f"Points shape: {point_cloud.points.shape}")
        print(f"Colors shape: {point_cloud.colors.shape}")
        print()
        print(f"Points range:")
        print(f"  X: [{point_cloud.points[:, 0].min():.3f}, {point_cloud.points[:, 0].max():.3f}]")
        print(f"  Y: [{point_cloud.points[:, 1].min():.3f}, {point_cloud.points[:, 1].max():.3f}]")
        print(f"  Z: [{point_cloud.points[:, 2].min():.3f}, {point_cloud.points[:, 2].max():.3f}]")
        print()
        
        # Tạo thư mục output nếu chưa có
        output_dir = os.path.dirname(output_ply)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # Lưu ra file .ply
        print(f"Saving to {output_ply}...")
        xyz = point_cloud.points
        rgb = (point_cloud.colors * 255.0).astype(np.uint8)  # Convert [0,1] to [0,255]
        storePly(output_ply, xyz, rgb)
        
        print()
        print("=" * 60)
        print("SUCCESS!")
        print("=" * 60)
        print(f"Point cloud saved to: {output_ply}")
        print(f"File size: {os.path.getsize(output_ply) / (1024*1024):.2f} MB")
        
    except Exception as e:
        print()
        print("=" * 60)
        print("ERROR!")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

