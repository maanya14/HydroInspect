"""
HydroInspect - Longitudinal Inspection Comparison Router
Registers repeat observations of the same dam component, computes visual
difference maps, evaluates defect area progression, and flags alignment uncertainty.
"""

import os
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
import cv2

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

    # Load masks if available
    mask_ref = None
    if ref_img_record.defects and ref_img_record.defects[0].segmentation:
        m_path = BASE_DIR / ref_img_record.defects[0].segmentation.mask_path
        if m_path.exists():
            mask_ref = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)

    mask_target = None
    if target_img_record.defects and target_img_record.defects[0].segmentation:
        m_path = BASE_DIR / target_img_record.defects[0].segmentation.mask_path
        if m_path.exists():
            mask_target = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)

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
        diff_path = UPLOAD_DIR / f"{stem}_diff.png"
        cv2.imwrite(str(diff_path), reg_result["difference_map"])
        diff_mask_rel = str(diff_path.relative_to(BASE_DIR))

    if reg_result.get("aligned_prev_image") is not None:
        aligned_path = UPLOAD_DIR / f"{stem}_aligned.jpg"
        cv2.imwrite(str(aligned_path), reg_result["aligned_prev_image"])
        aligned_rel = str(aligned_path.relative_to(BASE_DIR))

    mask_comp = reg_result.get("mask_comparison", {})
    area_change_pct = float(mask_comp.get("area_change_percentage", 0.0)) if isinstance(mask_comp, dict) else 0.0
    progression_trend = mask_comp.get("progression_trend", "Stable") if isinstance(mask_comp, dict) else "Stable"

    # Save to database
    comp_record = InspectionComparison(
        ref_inspection_id=req.ref_inspection_id,
        target_inspection_id=req.target_inspection_id,
        component_id=req.component_id,
        alignment_status=reg_result["alignment_status"],
        alignment_quality=reg_result["alignment_quality"],
        inliers_count=reg_result.get("ransac_inliers", 0),
        total_matches=reg_result.get("total_matches", 0),
        area_change_percentage=area_change_pct,
        previous_area_pixels=mask_comp.get("previous_defect_pixels", 0) if isinstance(mask_comp, dict) else 0,
        current_area_pixels=mask_comp.get("current_defect_pixels", 0) if isinstance(mask_comp, dict) else 0,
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
        "area_change_percentage": area_change_pct,
        "previous_area_pixels": mask_comp.get("previous_defect_pixels", 0) if isinstance(mask_comp, dict) else 0,
        "current_area_pixels": mask_comp.get("current_defect_pixels", 0) if isinstance(mask_comp, dict) else 0,
        "diff_mask_url": diff_mask_rel,
        "aligned_image_url": aligned_rel,
        "uncertainty_warning": reg_result.get("uncertainty_warning"),
        "progression_trend": progression_trend
    }
