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
import random
import json
from pathlib import Path
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        # Check if cams.config exists (priority over COLMAP)
        use_config = False
        config_paths = [
            os.path.join(args.source_path, "cams.config"),
        ]
        # Nếu source_path là output/{datasetId}/env_XXX/sfm_N, tìm origin/{datasetId}/cams.config
        path_parts = Path(args.source_path).parts
        if "output" in path_parts:
            try:
                output_idx = path_parts.index("output")
                if output_idx + 1 < len(path_parts):
                    dataset_id = path_parts[output_idx + 1]
                    origin_config = os.path.join("origin", dataset_id, "cams.config")
                    if os.path.exists(origin_config):
                        config_paths.append(origin_config)
                        use_config = True
            except (ValueError, IndexError):
                pass
        
        # Check các path khác
        for config_path in config_paths:
            if os.path.exists(config_path):
                use_config = True
                break
        
        if use_config:
            print(f"Found cams.config, using Config camera loader instead of COLMAP")
            focal_length = getattr(args, "config_focal_length", 1067.0)
            scene_info = sceneLoadTypeCallbacks["Config"](
                args.source_path,
                args.images,
                args.eval,
                face_only=getattr(args, "face_only", False),
                mask_dir=getattr(args, "face_mask_dir", None),
                mask_extension=getattr(args, "face_mask_extension", ".png"),
                focal_length=focal_length,
            )
        elif os.path.exists(os.path.join(args.source_path, "sparse")):
            # Support optional face-only training with external masks (EXR images preserved).
            scene_info = sceneLoadTypeCallbacks["Colmap"](
                args.source_path,
                args.images,
                args.eval,
                face_only=getattr(args, "face_only", False),
                mask_dir=getattr(args, "face_mask_dir", None),
                mask_extension=getattr(args, "face_mask_extension", ".png"),
            )
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            if scene_info.test_cameras:  # Only shuffle if test cameras exist
                random.shuffle(scene_info.test_cameras)

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            
            # Only load test cameras if they exist (skip in view mode if no test data)
            if scene_info.test_cameras and len(scene_info.test_cameras) > 0:
                print("Loading Test Cameras")
                self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)
            else:
                print("No Test Cameras - Skipping")
                self.test_cameras[resolution_scale] = []
        
        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]