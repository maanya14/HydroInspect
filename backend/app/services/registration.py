"""
HydroInspect - Longitudinal Inspection Registration & Change Detection Engine
"""

import cv2
import numpy as np
from typing import Any, Dict, Optional, Tuple


class InspectionRegistrationEngine:
    RNG_SEED = 7

    def __init__(
        self,
        min_match_count: int = 15,
        min_inlier_count: int = 9,
        min_inlier_ratio: float = 0.15,
        max_feature_dimension: int = 1600,
        lowe_ratio: float = 0.80,
        ransac_threshold: float = 8.0,
    ):
        self.min_match_count = min_match_count
        self.min_inlier_count = min_inlier_count
        self.min_inlier_ratio = min_inlier_ratio
        self.max_feature_dimension = max_feature_dimension
        self.lowe_ratio = lowe_ratio
        self.ransac_threshold = ransac_threshold
        try:
            self.detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02)
            self.algo = "SIFT"
        except (cv2.error, AttributeError):
            self.detector = cv2.ORB_create(nfeatures=5000)
            self.algo = "ORB"

    def _prepare_grayscale(self, image: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        if image.ndim == 2:
            gray = image
        elif image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        height, width = gray.shape[:2]
        scale = min(1.0, self.max_feature_dimension / max(height, width))
        if scale < 1.0:
            gray = cv2.resize(
                gray,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        contrast_range = float(np.percentile(gray, 95) - np.percentile(gray, 5))
        contrast_normalized = contrast_range < 80.0
        if contrast_normalized:
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

        return gray, scale, contrast_normalized

    @staticmethod
    def _coverage(points: np.ndarray, image_shape: Tuple[int, ...]) -> float:
        if len(points) < 3:
            return 0.0
        return float(cv2.contourArea(cv2.convexHull(points.astype(np.float32)))) / (
            image_shape[0] * image_shape[1]
        )

    def _validate_homography(
        self,
        homography: np.ndarray,
        source_points: np.ndarray,
        target_points: np.ndarray,
        inlier_mask: np.ndarray,
        img_prev_shape: Tuple[int, ...],
        img_curr_shape: Tuple[int, ...],
    ) -> Tuple[Optional[str], float, Optional[float], float]:
        inliers = inlier_mask.reshape(-1).astype(bool)
        inlier_count = int(np.count_nonzero(inliers))
        inlier_ratio = inlier_count / max(len(source_points), 1)
        if inlier_count < self.min_inlier_count:
            return (
                f"RANSAC found only {inlier_count} inliers; at least {self.min_inlier_count} are required.",
                inlier_ratio,
                None,
                0.0,
            )
        if inlier_ratio < self.min_inlier_ratio:
            return (
                f"RANSAC inlier ratio is too low ({inlier_ratio:.0%}; "
                f"at least {self.min_inlier_ratio:.0%} is required).",
                inlier_ratio,
                None,
                0.0,
            )

        source_inliers = source_points[inliers, 0, :]
        target_inliers = target_points[inliers, 0, :]
        source_coverage = self._coverage(source_inliers, img_prev_shape)
        target_coverage = self._coverage(target_inliers, img_curr_shape)
        if min(source_coverage, target_coverage) < 0.08:
            return (
                "RANSAC inliers are too spatially concentrated to validate the image alignment.",
                inlier_ratio,
                None,
                min(source_coverage, target_coverage),
            )

        if not np.isfinite(homography).all() or abs(homography[2, 2]) < 1e-8:
            return "Homography contains invalid or unnormalizable values.", inlier_ratio, None, min(source_coverage, target_coverage)

        normalized_h = homography / homography[2, 2]
        if np.linalg.matrix_rank(normalized_h) < 3 or np.linalg.cond(normalized_h) > 1e8:
            return "Homography is singular or numerically unstable.", inlier_ratio, None, min(source_coverage, target_coverage)

        try:
            inverse_h = np.linalg.inv(normalized_h)
            forward = cv2.perspectiveTransform(source_points[inliers], normalized_h)
            backward = cv2.perspectiveTransform(target_points[inliers], inverse_h)
        except (cv2.error, np.linalg.LinAlgError):
            return "Homography could not safely transform the matched points.", inlier_ratio, None, min(source_coverage, target_coverage)

        forward_error = np.linalg.norm(forward - target_points[inliers], axis=2).reshape(-1)
        backward_error = np.linalg.norm(backward - source_points[inliers], axis=2).reshape(-1)
        median_error = float(np.median(np.concatenate((forward_error, backward_error))))
        if not np.isfinite(median_error) or median_error > 3.0:
            return (
                f"Median symmetric reprojection error is too high ({median_error:.1f} px).",
                inlier_ratio,
                median_error,
                min(source_coverage, target_coverage),
            )

        prev_height, prev_width = img_prev_shape[:2]
        curr_height, curr_width = img_curr_shape[:2]
        corners = np.float32(
            [[[0, 0]], [[prev_width - 1, 0]], [[prev_width - 1, prev_height - 1]], [[0, prev_height - 1]]]
        )
        projected = cv2.perspectiveTransform(corners, normalized_h).reshape(-1, 2)
        if not np.isfinite(projected).all() or not cv2.isContourConvex(
            projected.astype(np.float32).reshape(-1, 1, 2)
        ):
            return "Homography maps the image corners to an invalid or folded region.", inlier_ratio, median_error, min(source_coverage, target_coverage)

        warped_area_ratio = cv2.contourArea(projected.astype(np.float32)) / (curr_height * curr_width)
        if not 0.5 <= warped_area_ratio <= 2.0:
            return (
                f"Projected image area is implausible ({warped_area_ratio:.2f}× the target frame).",
                inlier_ratio,
                median_error,
                min(source_coverage, target_coverage),
            )

        margin_x, margin_y = curr_width * 0.15, curr_height * 0.15
        if (
            np.any(projected[:, 0] < -margin_x)
            or np.any(projected[:, 0] > curr_width + margin_x)
            or np.any(projected[:, 1] < -margin_y)
            or np.any(projected[:, 1] > curr_height + margin_y)
        ):
            return (
                "Projected image corners fall too far outside the target frame.",
                inlier_ratio,
                median_error,
                min(source_coverage, target_coverage),
            )

        return None, inlier_ratio, median_error, min(source_coverage, target_coverage)

    def align_and_compare(
        self,
        img_prev: np.ndarray,
        img_curr: np.ndarray,
        mask_prev: Optional[np.ndarray] = None,
        mask_curr: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Registers the previous image to the current frame and compares masks only after validation."""
        gray_prev, scale_prev, normalized_prev = self._prepare_grayscale(img_prev)
        gray_curr, scale_curr, normalized_curr = self._prepare_grayscale(img_curr)

        kp_prev, des_prev = self.detector.detectAndCompute(gray_prev, None)
        kp_curr, des_curr = self.detector.detectAndCompute(gray_curr, None)
        keypoints_prev = len(kp_prev)
        keypoints_curr = len(kp_curr)
        preprocessing = (
            f"grayscale; feature resize {scale_prev:.2f}x/{scale_curr:.2f}x"
            + ("; CLAHE contrast normalization" if normalized_prev or normalized_curr else "")
        )

        if des_prev is None or des_curr is None or keypoints_prev < 4 or keypoints_curr < 4:
            return self._fallback_unaligned(
                img_prev,
                img_curr,
                mask_prev,
                warning="Insufficient visual keypoints detected on the dam surface.",
                keypoints_prev=keypoints_prev,
                keypoints_curr=keypoints_curr,
                preprocessing=preprocessing,
            )

        if self.algo == "SIFT":
            matcher = cv2.FlannBasedMatcher(
                dict(algorithm=1, trees=5),
                dict(checks=100),
            )
        else:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        cv2.setRNGSeed(self.RNG_SEED)
        raw_matches = matcher.knnMatch(des_prev, des_curr, k=2)
        raw_match_count = sum(1 for pair in raw_matches if pair)
        good_matches = [
            pair[0]
            for pair in raw_matches
            if len(pair) == 2 and pair[0].distance < self.lowe_ratio * pair[1].distance
        ]

        source_points = np.float32(
            [
                (kp_prev[match.queryIdx].pt[0] / scale_prev, kp_prev[match.queryIdx].pt[1] / scale_prev)
                for match in good_matches
            ]
        ).reshape(-1, 1, 2)
        target_points = np.float32(
            [
                (kp_curr[match.trainIdx].pt[0] / scale_curr, kp_curr[match.trainIdx].pt[1] / scale_curr)
                for match in good_matches
            ]
        ).reshape(-1, 1, 2)

        homography = None
        ransac_mask = None
        ransac_attempted = len(good_matches) >= 4
        if ransac_attempted:
            cv2.setRNGSeed(self.RNG_SEED)
            homography, ransac_mask = cv2.findHomography(
                source_points,
                target_points,
                cv2.RANSAC,
                self.ransac_threshold,
                maxIters=10000,
                confidence=0.995,
            )

        inliers_count = int(np.count_nonzero(ransac_mask)) if ransac_mask is not None else 0
        inlier_ratio = inliers_count / max(len(good_matches), 1)
        median_reprojection_error = None

        if homography is not None and ransac_mask is not None:
            validation_warning, inlier_ratio, median_error, inlier_coverage = self._validate_homography(
                homography,
                source_points,
                target_points,
                ransac_mask,
                img_prev.shape,
                img_curr.shape,
            )
            median_reprojection_error = round(median_error, 2) if median_error is not None else None
        else:
            validation_warning = "RANSAC could not estimate a homography from the good matches."
            inlier_coverage = 0.0

        if len(good_matches) < self.min_match_count:
            warning = (
                f"Low feature match count ({len(good_matches)}/{self.min_match_count}); "
                f"RANSAC diagnostic: {inliers_count} inliers. Reliable alignment was not established."
            )
        elif validation_warning:
            warning = validation_warning
        else:
            warning = None

        diagnostics = {
            "keypoints_prev": keypoints_prev,
            "keypoints_curr": keypoints_curr,
            "raw_match_count": raw_match_count,
            "good_match_count": len(good_matches),
            "ransac_attempted": ransac_attempted,
            "inlier_ratio": round(inlier_ratio, 3),
            "median_reprojection_error": median_reprojection_error,
            "inlier_coverage": round(inlier_coverage, 3),
            "preprocessing": preprocessing,
            "lowe_ratio": self.lowe_ratio,
            "ransac_threshold": self.ransac_threshold,
        }

        if warning:
            return self._fallback_unaligned(
                img_prev,
                img_curr,
                mask_prev,
                warning=warning,
                total_matches=len(good_matches),
                ransac_inliers=inliers_count,
                homography=homography,
                **diagnostics,
            )

        height_curr, width_curr = img_curr.shape[:2]
        normalized_h = homography / homography[2, 2]
        aligned_prev = cv2.warpPerspective(img_prev, normalized_h, (width_curr, height_curr))

        aligned_mask_prev = None
        if mask_prev is not None:
            aligned_mask_prev = cv2.warpPerspective(
                mask_prev,
                normalized_h,
                (width_curr, height_curr),
                flags=cv2.INTER_NEAREST,
            )

        gray_aligned = (
            cv2.cvtColor(aligned_prev, cv2.COLOR_BGR2GRAY)
            if aligned_prev.ndim == 3
            else aligned_prev
        )
        gray_target = (
            cv2.cvtColor(img_curr, cv2.COLOR_BGR2GRAY)
            if img_curr.ndim == 3
            else img_curr
        )
        diff = cv2.absdiff(gray_target, gray_aligned)
        _, diff_thresh = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)

        mask_diff_summary: Dict[str, Any] = {}
        if aligned_mask_prev is not None and mask_curr is not None:
            prev_bin = (aligned_mask_prev > 127).astype(np.uint8)
            curr_bin = (mask_curr > 127).astype(np.uint8)
            overlap = cv2.bitwise_and(curr_bin, prev_bin)
            new_defect = cv2.subtract(curr_bin, prev_bin)
            area_prev = int(np.sum(prev_bin))
            area_curr = int(np.sum(curr_bin))
            area_change_pct = round(((area_curr - area_prev) / max(area_prev, 1)) * 100.0, 2)
            mask_diff_summary = {
                "previous_defect_pixels": area_prev,
                "current_defect_pixels": area_curr,
                "overlapping_pixels": int(np.sum(overlap)),
                "new_defect_pixels": int(np.sum(new_defect)),
                "area_change_percentage": area_change_pct,
                "progression_trend": (
                    "Increasing Distress"
                    if area_change_pct > 5.0
                    else "Stable" if abs(area_change_pct) <= 5.0 else "Decreasing / Sealed"
                ),
            }

        alignment_quality = (
            "HIGH"
            if inliers_count >= 30 and inlier_ratio >= 0.5
            else "MODERATE"
        )
        return {
            "alignment_status": "SUCCESS",
            "alignment_quality": alignment_quality,
            "feature_detector": self.algo,
            "total_matches": len(good_matches),
            "ransac_inliers": inliers_count,
            "homography_matrix": normalized_h.tolist(),
            "uncertainty_warning": None,
            "aligned_prev_image": aligned_prev,
            "aligned_prev_mask": aligned_mask_prev,
            "difference_map": diff_thresh,
            "mask_comparison": mask_diff_summary,
            "homography_validated": True,
            **diagnostics,
        }

    def _fallback_unaligned(
        self,
        img_prev: np.ndarray,
        img_curr: np.ndarray,
        mask_prev: Optional[np.ndarray],
        warning: str,
        total_matches: int = 0,
        ransac_inliers: int = 0,
        homography: Optional[np.ndarray] = None,
        keypoints_prev: int = 0,
        keypoints_curr: int = 0,
        raw_match_count: int = 0,
        good_match_count: Optional[int] = None,
        ransac_attempted: bool = False,
        inlier_ratio: float = 0.0,
        median_reprojection_error: Optional[float] = None,
        inlier_coverage: float = 0.0,
        preprocessing: str = "grayscale",
        lowe_ratio: Optional[float] = None,
        ransac_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        return {
            "alignment_status": "UNCERTAIN",
            "alignment_quality": "LOW",
            "feature_detector": self.algo,
            "total_matches": total_matches,
            "ransac_inliers": ransac_inliers,
            "homography_matrix": homography.tolist() if homography is not None else None,
            "uncertainty_warning": f"UNCERTAINTY WARNING: {warning}",
            "aligned_prev_image": None,
            "aligned_prev_mask": None,
            "difference_map": None,
            "mask_comparison": {
                "progression_trend": "Indeterminate (Alignment Failed)",
                "note": "Camera perspective or surface conditions prevented reliable geometric registration.",
            },
            "homography_validated": False,
            "keypoints_prev": keypoints_prev,
            "keypoints_curr": keypoints_curr,
            "raw_match_count": raw_match_count,
            "good_match_count": total_matches if good_match_count is None else good_match_count,
            "ransac_attempted": ransac_attempted,
            "inlier_ratio": round(inlier_ratio, 3),
            "median_reprojection_error": median_reprojection_error,
            "inlier_coverage": round(inlier_coverage, 3),
            "preprocessing": preprocessing,
            "lowe_ratio": self.lowe_ratio if lowe_ratio is None else lowe_ratio,
            "ransac_threshold": self.ransac_threshold if ransac_threshold is None else ransac_threshold,
        }
