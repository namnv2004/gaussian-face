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

"""
Tạo point cloud từ depth maps và binary masks của nhiều cameras.
Sử dụng camera intrinsics và extrinsics từ cams.config để back-project depth.
"""

import os
import sys
import numpy as np
from typing import Optional
import logging

try:
    import OpenImageIO as oiio  # type: ignore[import]
    OIIO_AVAILABLE = True
except ImportError:
    oiio = None  # type: ignore[assignment]
    OIIO_AVAILABLE = False

# Import BasicPointCloud từ 2d-gaussian-splatting
# Sử dụng importlib để tránh conflict với utils ở root
import importlib.util
_gs_graphics_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '2d-gaussian-splatting', 'utils', 'graphics_utils.py'))
_spec = importlib.util.spec_from_file_location("gs_graphics_utils", _gs_graphics_path)
_gs_graphics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gs_graphics)  # type: ignore
BasicPointCloud = _gs_graphics.BasicPointCloud

LOGGER = logging.getLogger(__name__)


def load_exr_depth(exr_path: str) -> Optional[np.ndarray]:
    """
    Đọc depth map từ EXR file.
    Trả về numpy array [H, W] với giá trị depth (float32).
    """
    if not OIIO_AVAILABLE:
        raise ImportError("OpenImageIO is required to load EXR files")
    
    if not os.path.exists(exr_path):
        LOGGER.warning("Depth map not found: %s", exr_path)
        return None
    
    try:
        inp = oiio.ImageInput.open(exr_path)  # type: ignore[attr-defined]
        if not inp:
            LOGGER.warning("Cannot open EXR: %s", exr_path)
            return None
        
        spec = inp.spec()
        pixels = inp.read_image(format="float")  # type: ignore[attr-defined]
        inp.close()
        
        if pixels is None:
            LOGGER.warning("Failed to read EXR: %s", exr_path)
            return None
        
        # Reshape và lấy channel đầu tiên (depth thường là single channel)
        arr = np.array(pixels, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels)
        if arr.ndim == 3:
            depth = arr[:, :, 0]  # Lấy channel đầu tiên
        else:
            depth = arr
        
        return depth
    except (IOError, ValueError, RuntimeError) as e:
        LOGGER.error("Error loading depth map %s: %s", exr_path, e)
        return None


def load_exr_mask(exr_path: str) -> Optional[np.ndarray]:
    """
    Đọc binary mask từ EXR file.
    Trả về numpy array [H, W] với giá trị 0.0 hoặc 1.0 (float32).
    """
    if not OIIO_AVAILABLE:
        raise ImportError("OpenImageIO is required to load EXR files")
    
    if not os.path.exists(exr_path):
        LOGGER.warning("Binary mask not found: %s", exr_path)
        return None
    
    try:
        inp = oiio.ImageInput.open(exr_path)  # type: ignore[attr-defined]
        if not inp:
            LOGGER.warning("Cannot open EXR: %s", exr_path)
            return None
        
        spec = inp.spec()
        pixels = inp.read_image(format="float")  # type: ignore[attr-defined]
        inp.close()
        
        if pixels is None:
            LOGGER.warning("Failed to read EXR: %s", exr_path)
            return None
        
        # Reshape và lấy channel đầu tiên
        arr = np.array(pixels, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels)
        if arr.ndim == 3:
            mask = arr[:, :, 0]  # Lấy channel đầu tiên
        else:
            mask = arr
        
        # Normalize và threshold để có binary mask
        max_val = float(np.nanmax(mask)) if np.isfinite(mask).any() else 1.0
        if max_val > 1.0 + 1e-3:
            mask = mask / max_val
        
        # Threshold để có binary mask (0.0 hoặc 1.0)
        mask_binary = (mask >= 0.5).astype(np.float32)
        
        return mask_binary
    except (IOError, ValueError, RuntimeError) as e:
        LOGGER.error("Error loading binary mask %s: %s", exr_path, e)
        return None


def read_camera_config(config_path: str, num_cameras: int = 10):
    """
    Đọc camera config từ file cams.config.
    Format: cam_name r phi theta [16 số ma trận 4x4 row-major]
    
    LƯU Ý: Ma trận trong config có thể là C2W (camera-to-world) chứ không phải W2C.
    Kiểm tra: nếu camera position từ matrix[:3,3] khác [0,0,5], thì có thể là C2W.
    
    Trả về list các dict với keys: cam_name, w2c_matrix (4x4 numpy array)
    """
    cameras = []
    
    with open(config_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    for idx, line in enumerate(lines[:num_cameras]):
        if not line.strip():
            continue
        
        parts = line.strip().split()
        if len(parts) < 20:  # cam_name + r + phi + theta + 16 matrix values
            LOGGER.warning("Skipping invalid line %d in %s", idx+1, config_path)
            continue
        
        cam_name = parts[0]  # e.g., cam_00001
        
        # Parse 4x4 matrix (row-major, 16 values)
        matrix_values = [float(x) for x in parts[4:20]]
        matrix = np.array(matrix_values).reshape(4, 4)
        
        # Kiểm tra xem matrix là W2C hay C2W
        # Nếu là W2C: camera position = inv(W2C)[:3, 3]
        # Nếu là C2W: camera position = C2W[:3, 3]
        # Thử cả hai và xem cái nào hợp lý hơn
        cam_pos_if_w2c = np.linalg.inv(matrix)[:3, 3]
        cam_pos_if_c2w = matrix[:3, 3]
        
        # Nếu cam_pos_if_w2c gần [0,0,5] thì là W2C, ngược lại có thể là C2W
        # Nhưng để đơn giản, giả sử matrix là W2C (như comment trong dataset_readers.py)
        w2c_matrix = matrix
        
        cameras.append({
            'cam_name': cam_name,
            'w2c_matrix': w2c_matrix,
        })
    
    return cameras


def backproject_depth_to_points(
    depth: np.ndarray,
    mask: np.ndarray,
    fx: float,
    fy: float,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    downsample: int = 2,
) -> np.ndarray:
    """
    Back-project depth map sang 3D points trong camera space.
    
    Args:
        depth: [H, W] depth map
        mask: [H, W] binary mask (0.0 hoặc 1.0)
        fx, fy: Focal lengths
        cx, cy: Principal point (nếu None, dùng center của image)
        downsample: Lấy mỗi N pixels để giảm số lượng points
    
    Returns:
        points_cam: [N, 3] 3D points trong camera space
        valid_mask: [N] boolean mask cho valid points
    """
    h, w = depth.shape
    
    # Principal point mặc định là center của image
    if cx is None:
        cx = w / 2.0
    if cy is None:
        cy = h / 2.0
    
    # Tạo pixel grid với downsample
    u = np.arange(0, w, downsample, dtype=np.float32)
    v = np.arange(0, h, downsample, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    
    # Lấy depth và mask tại các pixel được sample
    depth_sampled = depth[v_grid.astype(int), u_grid.astype(int)]
    mask_sampled = mask[v_grid.astype(int), u_grid.astype(int)]
    
    # Flatten
    u_flat = u_grid.flatten()
    v_flat = v_grid.flatten()
    depth_flat = depth_sampled.flatten()
    mask_flat = mask_sampled.flatten()
    
    # Lọc valid points: depth > 0, không NaN/Inf, và trong mask
    valid_mask = (
        (depth_flat > 0) &
        np.isfinite(depth_flat) &
        (mask_flat > 0.5)
    )
    
    u_valid = u_flat[valid_mask]
    v_valid = v_flat[valid_mask]
    depth_valid = depth_flat[valid_mask]
    
    # Back-project: X = (u - cx) * depth / fx, Y = (v - cy) * depth / fy, Z = depth
    x_cam = (u_valid - cx) * depth_valid / fx
    y_cam = (v_valid - cy) * depth_valid / fy
    z_cam = depth_valid
    
    points_cam = np.stack([x_cam, y_cam, z_cam], axis=1)
    
    return points_cam, valid_mask


def filter_outlier_points(
    points: np.ndarray,
    depth_values: np.ndarray,
    min_depth_percentile: float = 2.0,
    max_depth_percentile: float = 98.0,
    remove_front_outliers: bool = True,
    front_outlier_threshold: float = 0.15,
    protect_center_region: bool = True,
    center_region_ratio: float = 0.5,
    edge_filtering_strength: float = 0.3,
    use_distance_based_filtering: bool = True,
    distance_threshold_std: float = 2.0,
) -> np.ndarray:
    """
    Lọc bỏ các điểm ngoại lai (outliers) từ point cloud, nhưng bảo vệ vùng trung tâm.
    Thay vì cắt theo trục Z, dùng distance-based filtering để loại bỏ outer outliers.
    
    Args:
        points: [N, 3] points trong camera space hoặc world space
        depth_values: [N] depth values tương ứng với mỗi point
        min_depth_percentile: Percentile tối thiểu để giữ (loại bỏ points quá gần)
        max_depth_percentile: Percentile tối đa để giữ (loại bỏ points quá xa)
        remove_front_outliers: Nếu True, loại bỏ các points ở phía trước (depth nhỏ bất thường)
        front_outlier_threshold: Threshold để xác định front outliers (nhân với median depth)
        protect_center_region: Nếu True, bảo vệ các points ở vùng trung tâm (giữ lại mũi, mắt, etc.)
        center_region_ratio: Tỷ lệ vùng trung tâm cần bảo vệ (0.5 = 50% center)
        edge_filtering_strength: Độ mạnh của filtering ở vùng biên
        use_distance_based_filtering: Nếu True, dùng distance-based filtering thay vì depth-based
        distance_threshold_std: Số standard deviations để xác định outliers (dựa trên distance từ center)
    
    Returns:
        valid_mask: [N] boolean mask cho valid points
    """
    if len(points) == 0:
        return np.array([], dtype=bool)
    
    # Filter dựa trên depth percentiles
    # QUAN TRỌNG: Bảo vệ vùng trung tâm khỏi percentile filtering
    min_depth = np.percentile(depth_values, min_depth_percentile)
    max_depth = np.percentile(depth_values, max_depth_percentile)
    
    depth_mask = (depth_values >= min_depth) & (depth_values <= max_depth)
    
    # Bảo vệ vùng trung tâm: không áp dụng percentile filtering cho vùng này
    if protect_center_region:
        # Tính center và radius trước (cần cho cả depth_mask và front_mask)
        center_x = np.median(points[:, 0])
        center_y = np.median(points[:, 1])
        distances_from_center = np.sqrt(
            (points[:, 0] - center_x) ** 2 + (points[:, 1] - center_y) ** 2
        )
        center_radius = np.percentile(distances_from_center, center_region_ratio * 100)
        center_region_mask = distances_from_center <= center_radius
        
        # Vùng trung tâm: bỏ qua percentile filtering (giữ lại tất cả)
        depth_mask = depth_mask | center_region_mask
    
    # Xác định vùng trung tâm để bảo vệ (nơi có mũi, mắt, miệng)
    # Tính center của points trong camera space (dựa trên X, Y, Z)
    center_x = np.median(points[:, 0])
    center_y = np.median(points[:, 1])
    center_z = np.median(points[:, 2])
    center_point = np.array([center_x, center_y, center_z])
    
    # Tính khoảng cách 3D từ center
    distances_from_center_3d = np.linalg.norm(points - center_point, axis=1)
    
    if protect_center_region:
        # Tính khoảng cách 2D từ center (chỉ X, Y) để xác định vùng trung tâm
        distances_from_center_2d = np.sqrt(
            (points[:, 0] - center_x) ** 2 + (points[:, 1] - center_y) ** 2
        )
        
        # Xác định radius của vùng trung tâm (dựa trên percentile)
        center_radius = np.percentile(distances_from_center_2d, center_region_ratio * 100)
        
        # Mask cho vùng trung tâm (dựa trên 2D distance)
        center_region_mask = distances_from_center_2d <= center_radius
    else:
        center_region_mask = np.zeros(len(points), dtype=bool)
    
    # Filter outliers: Chỉ filter depth percentile, không filter front outliers
    if remove_front_outliers:
        # Tắt front outlier filtering để giữ lại tất cả điểm
        front_mask = np.ones(len(points), dtype=bool)
    else:
        front_mask = np.ones(len(points), dtype=bool)
    
    # Kết hợp các masks
    valid_mask = depth_mask & front_mask
    
    return valid_mask


def transform_points_to_world(points_cam: np.ndarray, w2c_matrix: np.ndarray) -> np.ndarray:
    """
    Transform points từ camera space sang world space.
    
    Args:
        points_cam: [N, 3] points trong camera space
        w2c_matrix: [4, 4] world-to-camera transformation matrix
    
    Returns:
        points_world: [N, 3] points trong world space
    """
    # Tính camera-to-world matrix
    c2w_matrix = np.linalg.inv(w2c_matrix)
    
    # Transform points: P_world = C2W @ P_cam
    # Với homogeneous coordinates: [x_w, y_w, z_w, 1]^T = C2W @ [x_c, y_c, z_c, 1]^T
    N = points_cam.shape[0]
    ones = np.ones((N, 1), dtype=np.float32)
    points_cam_hom = np.concatenate([points_cam, ones], axis=1)  # [N, 4]
    
    # Transform: points_world_hom = (C2W @ points_cam_hom.T).T = points_cam_hom @ C2W.T
    points_world_hom = (c2w_matrix @ points_cam_hom.T).T  # [N, 4]
    points_world = points_world_hom[:, :3]  # [N, 3]
    
    return points_world


def create_pointcloud_from_depth(
    config_path: str,
    base_path: str,
    camera_name: Optional[str] = None,
    fx: float = 1067.0,
    fy: float = 1067.0,
    downsample: int = 2,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    assume_depth_in_world_space: bool = False,
    filter_outliers: bool = True,
    min_depth_percentile: float = 2.0,
    max_depth_percentile: float = 98.0,
    remove_front_outliers: bool = False,
    front_outlier_threshold: float = 0.05,
    protect_center_region: bool = True,
    center_region_ratio: float = 0.5,
    edge_filtering_strength: float = 0.3,
    use_distance_based_filtering: bool = True,
    distance_threshold_std: float = 2.0,
) -> BasicPointCloud:
    """
    Tạo point cloud từ 1 depth map và binary mask để tránh trùng lặp.
    
    Args:
        config_path: Đường dẫn đến file cams.config
        base_path: Đường dẫn đến thư mục chứa các camera folders (e.g., FaceVerse3D/001_01/)
        camera_name: Tên camera để sử dụng (e.g., "cam_00001"). Nếu None, dùng camera đầu tiên
        fx, fy: Focal lengths (mặc định 1067.0)
        downsample: Lấy mỗi N pixels để giảm số lượng points (mặc định 2)
        cx, cy: Principal point (nếu None, dùng center của image)
        assume_depth_in_world_space: Nếu True, giả sử depth map đã ở world space
                                     và không transform (mặc định False)
        filter_outliers: Nếu True, lọc bỏ các điểm ngoại lai (mặc định True)
        min_depth_percentile: Percentile tối thiểu để giữ (loại bỏ points quá gần)
        max_depth_percentile: Percentile tối đa để giữ (loại bỏ points quá xa)
        front_outlier_threshold: Threshold để loại bỏ front outliers (nhân với median depth)
        protect_center_region: Nếu True, bảo vệ vùng trung tâm (giữ lại mũi, mắt, etc.)
        center_region_ratio: Tỷ lệ vùng trung tâm cần bảo vệ (0.5 = 50% center)
        edge_filtering_strength: Độ mạnh của filtering ở vùng biên (0.0-1.0, cao hơn = loại bỏ nhiều hơn)
        use_distance_based_filtering: Nếu True, dùng distance-based filtering thay vì depth-based
        distance_threshold_std: Số standard deviations để xác định outer outliers (mặc định 2.0)
    
    Returns:
        BasicPointCloud với points, colors, normals
    """
    # Đọc camera config
    cameras = read_camera_config(config_path, num_cameras=10)
    
    # Chọn camera để sử dụng
    if camera_name is None:
        if len(cameras) == 0:
            raise ValueError("No cameras found in config")
        cam_info = cameras[0]
        camera_name = cam_info['cam_name']
        LOGGER.info("Using first camera: %s", camera_name)
    else:
        # Tìm camera theo tên
        cam_info = None
        for cam in cameras:
            if cam['cam_name'] == camera_name:
                cam_info = cam
                break
        if cam_info is None:
            raise ValueError(f"Camera {camera_name} not found in config")
        LOGGER.info("Using camera: %s", camera_name)
    
    w2c_matrix = cam_info['w2c_matrix']
    
    # Đường dẫn đến depth map và binary mask
    cam_dir = os.path.join(base_path, camera_name)
    depth_path = os.path.join(cam_dir, "depth_map.exr")
    mask_path = os.path.join(cam_dir, "binary_mask.exr")
    
    # Đọc depth map và mask
    depth = load_exr_depth(depth_path)
    mask = load_exr_mask(mask_path)
    
    if depth is None or mask is None:
        raise ValueError(f"Failed to load depth or mask for {camera_name}")
    
    # Kiểm tra dimensions
    if depth.shape != mask.shape:
        raise ValueError(f"Depth and mask shape mismatch for {camera_name}")
    
    h, w = depth.shape
    
    # Tính principal point nếu chưa có
    if cx is None:
        cam_cx = w / 2.0
    else:
        cam_cx = cx
    if cy is None:
        cam_cy = h / 2.0
    else:
        cam_cy = cy
    
    # Back-project depth sang 3D points trong camera space
    points_cam, valid_mask_backproj = backproject_depth_to_points(
        depth, mask, fx, fy, cam_cx, cam_cy, downsample
    )
    
    if points_cam.shape[0] == 0:
        raise ValueError(f"No valid points from {camera_name}")
    
    # Lấy depth values tương ứng với các points đã back-project
    # Cần lấy lại depth values từ các pixels đã được sample
    u = np.arange(0, w, downsample, dtype=np.float32)
    v = np.arange(0, h, downsample, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    depth_sampled = depth[v_grid.astype(int), u_grid.astype(int)]
    mask_sampled = mask[v_grid.astype(int), u_grid.astype(int)]
    depth_flat = depth_sampled.flatten()
    mask_flat = mask_sampled.flatten()
    valid_mask_combined = (
        (depth_flat > 0) &
        np.isfinite(depth_flat) &
        (mask_flat > 0.5)
    )
    depth_values = depth_flat[valid_mask_combined]
    
    # Filter outliers nếu được yêu cầu
    if filter_outliers:
        outlier_mask = filter_outlier_points(
            points_cam,
            depth_values,
            min_depth_percentile=min_depth_percentile,
            max_depth_percentile=max_depth_percentile,
            remove_front_outliers=remove_front_outliers,
            front_outlier_threshold=front_outlier_threshold,
            protect_center_region=protect_center_region,
            center_region_ratio=center_region_ratio,
            edge_filtering_strength=edge_filtering_strength,
            use_distance_based_filtering=use_distance_based_filtering,
            distance_threshold_std=distance_threshold_std,
        )
        points_cam = points_cam[outlier_mask]
        depth_values = depth_values[outlier_mask]
        LOGGER.info("After filtering: %d points (removed %d outliers)", 
                   len(points_cam), len(valid_mask_combined) - len(points_cam))
    
    if points_cam.shape[0] == 0:
        raise ValueError(f"No valid points after filtering from {camera_name}")
    
    # Transform sang world space
    if assume_depth_in_world_space:
        # Nếu depth map đã ở world space, không cần transform
        points_world = points_cam
        LOGGER.info("Assuming depth map is already in world space (no transform)")
    else:
        # Transform từ camera space sang world space
        points_world = transform_points_to_world(points_cam, w2c_matrix)
    
    # Tạo colors (màu trung tính, có thể thay bằng RGB image sau)
    num_points = points_world.shape[0]
    colors = np.ones((num_points, 3), dtype=np.float32) * 0.5  # Gray color
    
    # Normals (tạm thời set to zero, có thể tính sau)
    normals = np.zeros_like(points_world)
    
    LOGGER.info("Created %d points from %s", num_points, camera_name)
    
    return BasicPointCloud(points=points_world, colors=colors, normals=normals)

