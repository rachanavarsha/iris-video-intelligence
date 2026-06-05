"""
Background reconstruction — fills detected obstruction regions using OpenCV inpainting.
"""

import cv2
import numpy as np


def reconstruct_background(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Uses Navier-Stokes inpainting to fill regions marked by `mask`.
    mask: uint8 array, 255 = fill this region, 0 = keep as is.
    """
    if mask.max() == 0:
        return frame  # Nothing to remove

    # Dilate mask slightly to fully cover obstruction edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)

    clean = cv2.inpaint(frame, dilated_mask, inpaintRadius=5, flags=cv2.INPAINT_NS)
    return clean
