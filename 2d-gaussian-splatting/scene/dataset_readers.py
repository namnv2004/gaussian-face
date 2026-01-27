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

import logging
import os
import sys
from PIL import Image
from typing import NamedTuple, Optional
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
from utils.image_loader import load_image
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud

LOGGER = logging.getLogger(__name__)

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    mask_path: Optional[str] = None

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}


def _resolve_path(base_path: str, candidate: Optional[str]) -> Optional[str]:
    """Resolve candidate path relative to base_path if not absolute."""
    if not candidate:
        return None
    if os.path.isabs(candidate):
        return candidate
    return os.path.join(base_path, candidate)

def readColmapCameras(
    cam_extrinsics,
    cam_intrinsics,
    images_folder,
    mask_folder: Optional[str] = None,
    face_only: bool = False,
    mask_extension: str = ".png",
):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = load_image(image_path)

        mask_path: Optional[str] = None
        if mask_folder:
            base_name = os.path.splitext(os.path.basename(extr.name))[0]
            candidate_mask = os.path.join(mask_folder, base_name + mask_extension)
            alt_candidate = os.path.join(mask_folder, os.path.basename(extr.name))
            if os.path.exists(candidate_mask):
                mask_path = candidate_mask
            elif os.path.exists(alt_candidate):
                mask_path = alt_candidate
            elif face_only:
                LOGGER.warning("Face mask not found for %s", image_name)

        cam_info = CameraInfo(
            uid=uid,
            R=R,
            T=T,
            FovY=FovY,
            FovX=FovX,
            image=image,
            image_path=image_path,
            image_name=image_name,
            width=width,
            height=height,
            mask_path=mask_path,
        )
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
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

def readColmapSceneInfo(
    path,
    images,
    eval,
    llffhold: int = 8,
    face_only: bool = False,
    mask_dir: Optional[str] = None,
    mask_extension: str = ".png",
):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    images_folder = _resolve_path(path, reading_dir) or os.path.join(path, "images")
    mask_folder = _resolve_path(path, mask_dir)
    if face_only and not mask_folder:
        candidate_masks = os.path.join(os.path.dirname(images_folder), "masks")
        mask_folder = candidate_masks if os.path.isdir(candidate_masks) else None

    cam_infos_unsorted = readColmapCameras(
        cam_extrinsics=cam_extrinsics,
        cam_intrinsics=cam_intrinsics,
        images_folder=images_folder,
        mask_folder=mask_folder,
        face_only=face_only,
        mask_extension=mask_extension,
    )
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = load_image(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy 
            FovX = fovx
            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, extension=".png"):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readConfigCameras(
    config_path: str,
    images_folder: str,
    mask_folder: Optional[str] = None,
    face_only: bool = False,
    mask_extension: str = ".png",
    focal_length: float = 1067.0,
):
    """
    Đọc cameras từ file cams.config
    Format: cam_name r phi theta [16 số ma trận 4x4 row-major]
    Ma trận 4x4 là world-to-camera (W2C) transformation matrix
    """
    cam_infos = []
    
    with open(config_path, 'r') as f:
        lines = f.readlines()
    
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        
        parts = line.strip().split()
        if len(parts) < 20:  # cam_name + r + phi + theta + 16 matrix values
            LOGGER.warning(f"Skipping invalid line {idx+1} in {config_path}")
            continue
        
        cam_name = parts[0]  # e.g., cam_00001
        r = float(parts[1])
        phi = float(parts[2])
        theta = float(parts[3])
        
        # Parse 4x4 matrix (row-major, 16 values)
        matrix_values = [float(x) for x in parts[4:20]]
        w2c_matrix = np.array(matrix_values).reshape(4, 4)
        
        # Extract R and T from W2C matrix
        # W2C = [R | T; 0 0 0 1]
        # Trong COLMAP format, R được lưu transposed
        w2c_rot = w2c_matrix[:3, :3]
        R = np.transpose(w2c_rot)  # R is stored transposed due to 'glm' in CUDA code
        T = w2c_matrix[:3, 3]
        
        # Load image để lấy dimensions
        image_name_base = cam_name  # e.g., cam_00001
        # Tìm file ảnh (có thể là .exr, .png, etc.)
        image_path = None
        for ext in ['.exr', '.png', '.jpg', '.jpeg']:
            candidate = os.path.join(images_folder, image_name_base + ext)
            if os.path.exists(candidate):
                image_path = candidate
                break
        
        if image_path is None:
            LOGGER.warning(f"Image not found for {cam_name} in {images_folder}")
            continue
        
        image = load_image(image_path)
        # load_image returns PIL Image
        width, height = image.size
        
        # Tính FovX, FovY từ focal_length
        FovY = focal2fov(focal_length, height)
        FovX = focal2fov(focal_length, width)
        
        # Tìm mask nếu có
        mask_path: Optional[str] = None
        if mask_folder:
            base_name = image_name_base
            candidate_mask = os.path.join(mask_folder, base_name + mask_extension)
            alt_candidate = os.path.join(mask_folder, os.path.basename(image_path))
            if os.path.exists(candidate_mask):
                mask_path = candidate_mask
            elif os.path.exists(alt_candidate):
                mask_path = alt_candidate
            elif face_only:
                LOGGER.warning(f"Face mask not found for {image_name_base}")
        
        cam_info = CameraInfo(
            uid=idx,
            R=R,
            T=T,
            FovY=FovY,
            FovX=FovX,
            image=image,
            image_path=image_path,
            image_name=image_name_base,
            width=width,
            height=height,
            mask_path=mask_path,
        )
        cam_infos.append(cam_info)
    
    return cam_infos


def readConfigSceneInfo(
    path: str,
    images: Optional[str] = None,
    eval: bool = False,
    llffhold: int = 8,
    face_only: bool = False,
    mask_dir: Optional[str] = None,
    mask_extension: str = ".png",
    focal_length: float = 1067.0,
):
    """
    Đọc scene info từ cams.config file
    Tìm file cams.config trong origin/{datasetId}/ hoặc path/
    """
    # Tìm cams.config - có thể ở origin/{datasetId}/ hoặc trong path
    config_path = None
    possible_paths = [
        os.path.join(path, "cams.config"),
        os.path.join(os.path.dirname(path), "cams.config"),
    ]
    
    # Nếu path chứa output/{datasetId}/env_XXX/sfm_N, tìm origin/{datasetId}/cams.config
    path_parts = Path(path).parts
    if "output" in path_parts:
        try:
            output_idx = path_parts.index("output")
            if output_idx + 1 < len(path_parts):
                dataset_id = path_parts[output_idx + 1]
                origin_config = os.path.join("origin", dataset_id, "cams.config")
                if os.path.exists(origin_config):
                    config_path = origin_config
        except (ValueError, IndexError):
            pass
    
    # Thử các path khác
    if config_path is None:
        for candidate in possible_paths:
            if os.path.exists(candidate):
                config_path = candidate
                break
    
    if config_path is None:
        raise FileNotFoundError(f"cams.config not found. Searched: {possible_paths}")
    
    print(f"Reading cameras from {config_path}")
    
    reading_dir = "images" if images is None else images
    images_folder = _resolve_path(path, reading_dir) or os.path.join(path, "images")
    mask_folder = _resolve_path(path, mask_dir)
    if face_only and not mask_folder:
        candidate_masks = os.path.join(os.path.dirname(images_folder), "masks")
        mask_folder = candidate_masks if os.path.isdir(candidate_masks) else None
    
    cam_infos_unsorted = readConfigCameras(
        config_path=config_path,
        images_folder=images_folder,
        mask_folder=mask_folder,
        face_only=face_only,
        mask_extension=mask_extension,
        focal_length=focal_length,
    )
    cam_infos = sorted(cam_infos_unsorted.copy(), key=lambda x: x.image_name)
    
    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []
    
    nerf_normalization = getNerfppNorm(train_cam_infos)
    
    # Tạo point cloud từ COLMAP nếu có, hoặc random
    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    
    if os.path.exists(ply_path):
        try:
            pcd = fetchPly(ply_path)
        except:
            pcd = None
    elif os.path.exists(bin_path) or os.path.exists(txt_path):
        print("Converting point3d to .ply...")
        try:
            if os.path.exists(bin_path):
                xyz, rgb, _ = read_points3D_binary(bin_path)
            else:
                xyz, rgb, _ = read_points3D_text(txt_path)
            storePly(ply_path, xyz, rgb)
            pcd = fetchPly(ply_path)
        except:
            pcd = None
    else:
        # Tạo random point cloud nếu không có
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))
        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    
    scene_info = SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path if os.path.exists(ply_path) else os.path.join(path, "points3d.ply")
    )
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender": readNerfSyntheticInfo,
    "Config": readConfigSceneInfo,
}