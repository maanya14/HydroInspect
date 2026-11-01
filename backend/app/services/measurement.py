"""
HydroInspect - Defect Morphometric Quantification & Physical Calibration Engine
Extracts rigorous geometric parameters from segmentation masks:
- Skeletonized crack length (geodesic pixel distance)
- Maximum aperture (crack width via distance transform)
- Mean aperture
- Total area and perimeter
- Calibrated physical unit conversion (mm / cm) with calibration metadata
"""

import math
import numpy as np
import cv2
from typing import Dict, Any, Optional, Tuple


class DefectMeasurementEngine:
    @staticmethod
    def measure_defect_mask(
        mask: np.ndarray,
        scale_mm_per_pixel: Optional[float] = None,
        defect_type: str = "crack"
    ) -> Dict[str, Any]:
        """
        Quantifies geometric properties of a binary defect mask (0=bg, 255=defect).
        """
        if mask is None or not np.any(mask > 0):
            return {
                "pixel_area": 0,
                "pixel_length": 0.0,
                "pixel_max_width": 0.0,
                "pixel_mean_width": 0.0,
                "pixel_perimeter": 0.0,
                "bounding_box": [0, 0, 0, 0],
                "is_calibrated": False,
                "metric_length_mm": None,
                "metric_max_width_mm": None,
                "metric_area_cm2": None,
                "calibration_status": "No defect pixels detected"
            }

        binary = (mask > 127).astype(np.uint8) * 255
        pixel_area = int(np.sum(binary > 0))

        # 1. Bounding box & Contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"pixel_area": pixel_area, "is_calibrated": False}

        # Largest contour
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        pixel_perimeter = float(cv2.arcLength(c, closed=True))

        # 2. Maximum Width via Distance Transform
        # Distance transform assigns each defect pixel its Euclidean distance to nearest background pixel
        dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        max_radius = float(np.max(dist_transform))
        pixel_max_width = max_radius * 2.0  # Diameter of maximum inscribed circle

        # 3. Morphological Skeletonization for Crack Length
        # Thinning down to 1-pixel medial axis
        skeleton = DefectMeasurementEngine._skeletonize(binary)
        pixel_length = float(np.sum(skeleton > 0))

        # Mean width = Area / Length (if length > 0)
        pixel_mean_width = float(pixel_area / max(pixel_length, 1.0))

        # 4. Calibration & Physical Conversion
        is_calibrated = False
        metric_length_mm = None
        metric_max_width_mm = None
        metric_area_cm2 = None
        calibration_status = "Uncalibrated: Dimensions expressed in screen pixels"

        if scale_mm_per_pixel is not None and scale_mm_per_pixel > 0:
            is_calibrated = True
            metric_length_mm = round(pixel_length * scale_mm_per_pixel, 2)
            metric_max_width_mm = round(pixel_max_width * scale_mm_per_pixel, 2)
            # Area in cm^2 = (pixel_area * (scale_mm)^2) / 100
            metric_area_cm2 = round((pixel_area * (scale_mm_per_pixel ** 2)) / 100.0, 3)
            calibration_status = f"Calibrated ({scale_mm_per_pixel:.4f} mm/px)"

        return {
            "defect_type": defect_type,
            "pixel_area": pixel_area,
            "pixel_length": round(pixel_length, 2),
            "pixel_max_width": round(pixel_max_width, 2),
            "pixel_mean_width": round(pixel_mean_width, 2),
            "pixel_perimeter": round(pixel_perimeter, 2),
            "bounding_box": [int(x), int(y), int(w), int(h)],
            "is_calibrated": is_calibrated,
            "scale_mm_per_pixel": scale_mm_per_pixel,
            "metric_length_mm": metric_length_mm,
            "metric_max_width_mm": metric_max_width_mm,
            "metric_area_cm2": metric_area_cm2,
            "calibration_status": calibration_status
        }

    @staticmethod
    def _skeletonize(img: np.ndarray) -> np.ndarray:
        """Zhang-Suen thinning / morphological erosion skeletonization."""
        size = np.size(img)
        skel = np.zeros(img.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        done = False
        temp_img = img.copy()

        while not done:
            eroded = cv2.erode(temp_img, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(temp_img, temp)
            skel = cv2.bitwise_or(skel, temp)
            temp_img = eroded.copy()

            zeros = size - cv2.countNonZero(temp_img)
            if zeros == size:
                done = True

        return skel
