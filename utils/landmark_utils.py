"""
Utilities for working with MediaPipe face landmarks.

These helpers keep preprocessing scripts small and readable, while
centralising mediapipe-specific logic for face-only reconstruction
pipelines.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Optional, Sequence, Tuple

import mediapipe as mp
import numpy as np

# Indices that trace the outer face contour in MediaPipe's 468-landmark topology.
FACE_OVAL_LANDMARKS: Tuple[int, ...] = (
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
    10,
)


@contextmanager
def build_face_mesh(
    max_num_faces: int = 1,
    refine_landmarks: bool = False,
    static_image_mode: bool = False,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
):
    """
    Context manager that yields a configured MediaPipe FaceMesh instance.

    Always prefer using this wrapper to ensure mediapipe resources are
    released even if preprocessing fails midway.
    """
    mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static_image_mode,
        max_num_faces=max_num_faces,
        refine_landmarks=refine_landmarks,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    try:
        yield mesh
    finally:
        mesh.close()


def extract_face_polygon(
    landmarks: Sequence, image_shape: Tuple[int, int], margin: float = 0.2
) -> Optional[np.ndarray]:
    """
    Build a 2D polygon (pixel coordinates) that outlines the face oval.

    Args:
        landmarks: MediaPipe NormalizedLandmark list for a single face.
        image_shape: (height, width) of the source image.
        margin: Isotropic expansion ratio applied to the polygon.

    Returns:
        np.ndarray of shape (N, 2) with int32 pixel coordinates, or None
        if required landmarks are not present.
    """
    height, width = image_shape
    if not landmarks:
        return None

    oval_points: Iterable[Tuple[float, float]] = []
    for idx in FACE_OVAL_LANDMARKS:
        try:
            landmark = landmarks[idx]
        except IndexError:
            return None
        x = np.clip(landmark.x * width, 0, width - 1)
        y = np.clip(landmark.y * height, 0, height - 1)
        oval_points.append((x, y))

    polygon = np.asarray(oval_points, dtype=np.float32)
    if polygon.size == 0:
        return None

    centroid = polygon.mean(axis=0, keepdims=True)
    scaled = (polygon - centroid) * (1.0 + margin) + centroid

    scaled[:, 0] = np.clip(scaled[:, 0], 0, width - 1)
    scaled[:, 1] = np.clip(scaled[:, 1], 0, height - 1)

    return scaled.astype(np.int32)


def polygon_to_mask(
    polygon: np.ndarray, image_shape: Tuple[int, int]
) -> np.ndarray:
    """
    Rasterise a polygon into a binary mask.

    Args:
        polygon: Array of shape (N, 2) in pixel coordinates.
        image_shape: (height, width) tuple.

    Returns:
        np.ndarray mask of shape (H, W) with dtype uint8, values in {0, 1}.
    """
    import cv2  # type: ignore[import]  # Local import keeps cv2 optional.

    mask = np.zeros(image_shape, dtype=np.uint8)
    if polygon is None or len(polygon) < 3:
        return mask
    cv2.fillConvexPoly(mask, polygon.reshape((-1, 1, 2)), 1)
    return mask

