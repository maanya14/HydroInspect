"""
HydroInspect - Longitudinal Inspection Comparison Router
Registers repeat observations of the same dam component, computes visual
difference maps, evaluates defect area progression, and flags alignment uncertainty.
"""

from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
import cv2
import numpy as np

from backend.app.config import ROOT_DIR, UPLOADS_DIR
from backend.app.database import get_db
from backend.app.models.entities import Inspection, InspectionComparison, InspectionImage
from backend.app.schemas.schemas import ComparisonRequest, ComparisonResponse
from backend.app.services.registration import InspectionRegistrationEngine

router = APIRouter(prefix="/api/comparison", tags=["Inspection Comparison"])
BASE_DIR = ROOT_DIR

_registration_engine: Optional[InspectionRegistrationEngine] = None

def get_registration_engine():
    global _registration_engine
    if _registration_engine is None:
        _registration_engine = InspectionRegistrationEngine(min_match_count=15)
    return _registration_engine


def _load_defect_mask(image_record: InspectionImage) -> Optional[np.ndarray]:
    mask_paths = []
    if image_record.segmentation_result:
        mask_paths.append(image_record.segmentation_result.mask_path)
    if image_record.defects and image_record.defects[0].segmentation:
        mask_paths.append(image_record.defects[0].segmentation.mask_path)

    for stored_path in mask_paths:
        mask_path = BASE_DIR / stored_path
        if not mask_path.is_file():
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        if mask.ndim == 2:
            return mask

        color = mask[:, :, :3]
        if np.array_equal(color[:, :, 0], color[:, :, 1]) and np.array_equal(color[:, :, 1], color[:, :, 2]):
            return cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        return np.any(color != 0, axis=2).astype(np.uint8) * 255
    return None


@router.post("/align", response_model=ComparisonResponse)
def align_and_compare_inspections(
    req: ComparisonRequest,
    db: Session = Depends(get_db),
    engine: InspectionRegistrationEngine = Depends(get_registration_engine)
):
    ref_ins = db.query(Inspection).filter(Inspection.id == req.ref_inspection_id).first()
    target_ins = db.query(Inspection).filter(Inspection.id == req.target_inspection_id).first()

    if not ref_ins or not target_ins:
        raise HTTPException(status_code=404, detail="One or both inspection records not found")

    if not ref_ins.images or not target_ins.images:
        raise HTTPException(status_code=400, detail="Both inspections must have at least one inspection image")

    ref_img_record = ref_ins.images[0]
    target_img_record = target_ins.images[0]

    ref_path = BASE_DIR / ref_img_record.file_path
    target_path = BASE_DIR / target_img_record.file_path

    if not ref_path.exists() or not target_path.exists():
        raise HTTPException(status_code=404, detail="Inspection image files not found on disk")

    img_ref = cv2.imread(str(ref_path))
    img_target = cv2.imread(str(target_path))

    # Prefer the independent full-image segmentation masks; older inspections
    # may only have per-detection masks.
    mask_ref = _load_defect_mask(ref_img_record)
    mask_target = _load_defect_mask(target_img_record)

    # Run feature registration
    reg_result = engine.align_and_compare(
        img_prev=img_ref,
        img_curr=img_target,
        mask_prev=mask_ref,
        mask_curr=mask_target
    )

    # Save output artifacts
    stem = f"comp_{req.ref_inspection_id}_{req.target_inspection_id}"
    diff_mask_rel = None
    aligned_rel = None

    if reg_result.get("difference_map") is not None:
        diff_path = UPLOADS_DIR / f"{stem}_diff.png"
        cv2.imwrite(str(diff_path), reg_result["difference_map"])
        diff_mask_rel = str(diff_path.relative_to(BASE_DIR))

    if reg_result["alignment_status"] == "SUCCESS" and reg_result.get("aligned_prev_image") is not None:
        aligned_path = UPLOADS_DIR / f"{stem}_aligned.jpg"
        cv2.imwrite(str(aligned_path), reg_result["aligned_prev_image"])
        aligned_rel = str(aligned_path.relative_to(BASE_DIR))

    mask_comp = reg_result.get("mask_comparison", {})
    metric_keys = (
        "area_change_percentage",
        "previous_defect_pixels",
        "current_defect_pixels",
    )
    metrics_available = (
        reg_result["alignment_status"] == "SUCCESS"
        and isinstance(mask_comp, dict)
        and all(key in mask_comp for key in metric_keys)
    )
    if metrics_available:
        area_change_pct = float(mask_comp["area_change_percentage"])
        previous_area_pixels = int(mask_comp["previous_defect_pixels"])
        current_area_pixels = int(mask_comp["current_defect_pixels"])
        progression_trend = mask_comp["progression_trend"]
        metric_warning = None
    else:
        area_change_pct = None
        previous_area_pixels = None
        current_area_pixels = None
        progression_trend = (
            mask_comp.get("progression_trend", "Indeterminate (Defect Masks Unavailable)")
            if isinstance(mask_comp, dict)
            else "Indeterminate (Defect Masks Unavailable)"
        )
        metric_warning = (
            "Defect surface change is unavailable because the images could not be reliably aligned."
            if reg_result["alignment_status"] != "SUCCESS"
            else "Defect surface change is unavailable because one or both inspections have no usable segmentation mask."
        )

    # Save to database
    comp_record = InspectionComparison(
        ref_inspection_id=req.ref_inspection_id,
        target_inspection_id=req.target_inspection_id,
        component_id=req.component_id,
        alignment_status=reg_result["alignment_status"],
        alignment_quality=reg_result["alignment_quality"],
        inliers_count=reg_result.get("ransac_inliers", 0),
        total_matches=reg_result.get("total_matches", 0),
        area_change_percentage=area_change_pct if area_change_pct is not None else 0.0,
        previous_area_pixels=previous_area_pixels if previous_area_pixels is not None else 0,
        current_area_pixels=current_area_pixels if current_area_pixels is not None else 0,
        diff_mask_path=diff_mask_rel,
        aligned_image_path=aligned_rel,
        uncertainty_warning=reg_result.get("uncertainty_warning"),
        progression_trend=progression_trend
    )
    db.add(comp_record)
    db.commit()
    db.refresh(comp_record)

    return {
        "id": comp_record.id,
        "ref_inspection_id": req.ref_inspection_id,
        "target_inspection_id": req.target_inspection_id,
        "component_id": req.component_id,
        "alignment_status": reg_result["alignment_status"],
        "alignment_quality": reg_result["alignment_quality"],
        "inliers_count": reg_result.get("ransac_inliers", 0),
        "total_matches": reg_result.get("total_matches", 0),
        "keypoints_prev": reg_result.get("keypoints_prev", 0),
        "keypoints_curr": reg_result.get("keypoints_curr", 0),
        "raw_match_count": reg_result.get("raw_match_count", 0),
        "good_match_count": reg_result.get("good_match_count", 0),
        "ransac_attempted": reg_result.get("ransac_attempted", False),
        "inlier_ratio": reg_result.get("inlier_ratio", 0.0),
        "median_reprojection_error": reg_result.get("median_reprojection_error"),
        "inlier_coverage": reg_result.get("inlier_coverage", 0.0),
        "homography_validated": reg_result.get("homography_validated", False),
        "feature_detector": reg_result.get("feature_detector", "SIFT"),
        "lowe_ratio": reg_result.get("lowe_ratio", 0.80),
        "ransac_threshold": reg_result.get("ransac_threshold", 8.0),
        "min_match_count": engine.min_match_count,
        "preprocessing": reg_result.get("preprocessing", "grayscale"),
        "area_change_percentage": area_change_pct,
        "previous_area_pixels": previous_area_pixels,
        "current_area_pixels": current_area_pixels,
        "diff_mask_url": diff_mask_rel,
        "aligned_image_url": aligned_rel,
        "uncertainty_warning": reg_result.get("uncertainty_warning"),
        "progression_trend": progression_trend,
        "metric_warning": metric_warning
    }
