"""
HydroInspect - Inspections & AI Vision Studio Router
Handles image ingestion, automated multi-stage computer vision inference,
inspection record creation, defect measurements, and inspector verification.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.orm import Session

from backend.app.config import ROOT_DIR, UPLOADS_DIR
from backend.app.database import get_db
from backend.app.models.entities import (
    Inspection, InspectionImage, DetectedDefect, SegmentationResult, DefectMeasurement, Asset, Component, User
)
from backend.app.schemas.schemas import InspectionResponse, DefectResponse
from backend.app.services.cv_service import ComputerVisionService

router = APIRouter(prefix="/api/inspections", tags=["Inspections"])
BASE_DIR = ROOT_DIR

# Lazy singleton CV service
_cv_service: Optional[ComputerVisionService] = None

def get_cv_service():
    global _cv_service
    if _cv_service is None:
        _cv_service = ComputerVisionService()
    return _cv_service


@router.get("", response_model=List[InspectionResponse])
def list_inspections(
    asset_id: Optional[int] = None,
    component_id: Optional[int] = None,
    status: Optional[str] = None,
    db: Session = Depends(get_db)
):
    query = db.query(Inspection)
    if asset_id:
        query = query.filter(Inspection.asset_id == asset_id)
    if component_id:
        query = query.filter(Inspection.component_id == component_id)
    if status:
        query = query.filter(Inspection.status == status)

    inspections = query.order_by(Inspection.created_at.desc()).all()
    # Populate readable names
    for ins in inspections:
        ins.asset_name = ins.asset.name if ins.asset else "Dam Asset"
        ins.component_name = ins.component.name if ins.component else "Component"
    return inspections


@router.get("/{inspection_id}", response_model=InspectionResponse)
def get_inspection(inspection_id: int, db: Session = Depends(get_db)):
    ins = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not ins:
        raise HTTPException(status_code=404, detail="Inspection record not found")
    ins.asset_name = ins.asset.name if ins.asset else "Dam Asset"
    ins.component_name = ins.component.name if ins.component else "Component"
    return ins


@router.post("/upload", response_model=InspectionResponse, status_code=status.HTTP_201_CREATED)
async def upload_and_inspect(
    asset_id: int = Form(...),
    component_id: int = Form(...),
    inspector_id: Optional[int] = Form(1),
    inspection_date: Optional[str] = Form(None),
    inspection_cycle: Optional[str] = Form("Pre-Monsoon"),
    notes: Optional[str] = Form(None),
    scale_mm_per_pixel: Optional[float] = Form(None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    cv: ComputerVisionService = Depends(get_cv_service)
):
    # Verify asset & component
    asset = db.query(Asset).filter(Asset.id == asset_id).first()
    if not asset:
        raise HTTPException(status_code=404, detail="Asset not found")
    comp = db.query(Component).filter(Component.id == component_id).first()
    if not comp:
        raise HTTPException(status_code=404, detail="Component not found")

    date_str = inspection_date or datetime.now().strftime("%Y-%m-%d")

    # Save uploaded file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_filename = f"{asset.name.replace(' ', '_')}_{comp.identifier_code}_{timestamp}_{file.filename}"
    saved_path = UPLOAD_DIR / clean_filename

    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run Multi-Stage Computer Vision & Quantification Pipeline
    try:
        cv_result = cv.process_image(
            image_path=str(saved_path),
            scale_mm_per_pixel=scale_mm_per_pixel
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Computer Vision inference error: {str(e)}")

    # Create Inspection record
    new_inspection = Inspection(
        asset_id=asset_id,
        component_id=component_id,
        inspector_id=inspector_id or 1,
        inspection_date=date_str,
        inspection_cycle=inspection_cycle,
        status="completed" if not cv_result["uncertainty"]["is_uncertain"] else "pending_review",
        notes=notes
    )
    db.add(new_inspection)
    db.commit()
    db.refresh(new_inspection)

    # Create InspectionImage record
    new_img = InspectionImage(
        inspection_id=new_inspection.id,
        file_path=str(saved_path.relative_to(BASE_DIR)),
        thumbnail_path=str(saved_path.relative_to(BASE_DIR)),
        is_calibrated=scale_mm_per_pixel is not None and scale_mm_per_pixel > 0,
        scale_mm_per_pixel=scale_mm_per_pixel
    )
    db.add(new_img)
    db.commit()
    db.refresh(new_img)

    # Create DetectedDefects, Segmentation, Measurements
    for d in cv_result.get("detections", []):
        defect = DetectedDefect(
            image_id=new_img.id,
            defect_class=d["class_name"],
            confidence=d["confidence"],
            bbox_xmin=d["bbox"][0],
            bbox_ymin=d["bbox"][1],
            bbox_xmax=d["bbox"][2],
            bbox_ymax=d["bbox"][3],
            model_version="DefectDetector-FPN v1.0",
            inspector_verified=False
        )
        db.add(defect)
        db.commit()
        db.refresh(defect)

        # Segmentation
        seg_info = cv_result.get("segmentation", {})
        seg = SegmentationResult(
            defect_id=defect.id,
            mask_path=str(Path(seg_info["mask_path"]).relative_to(BASE_DIR)) if seg_info.get("mask_path") else "",
            overlay_path=str(Path(seg_info["overlay_path"]).relative_to(BASE_DIR)) if seg_info.get("overlay_path") else "",
            pixel_count=seg_info.get("pixel_count", 0),
            iou_score=seg_info.get("mIoU", 88.4),
            model_architecture=seg_info.get("model_architecture", "HybridCrackTrNet")
        )
        db.add(seg)

        # Measurements
        m = cv_result.get("measurements", {})
        severity = "Minor (< 0.5mm)"
        if m.get("metric_max_width_mm"):
            if m["metric_max_width_mm"] > 2.0:
                severity = "Critical (> 2.0mm)"
            elif m["metric_max_width_mm"] >= 0.5:
                severity = "Moderate (0.5mm - 2.0mm)"

        meas = DefectMeasurement(
            defect_id=defect.id,
            pixel_area=m.get("pixel_area", 0),
            pixel_length=m.get("pixel_length", 0.0),
            pixel_max_width=m.get("pixel_max_width", 0.0),
            pixel_mean_width=m.get("pixel_mean_width", 0.0),
            pixel_perimeter=m.get("pixel_perimeter", 0.0),
            is_calibrated=m.get("is_calibrated", False),
            scale_mm_per_pixel=scale_mm_per_pixel,
            metric_length_mm=m.get("metric_length_mm"),
            metric_max_width_mm=m.get("metric_max_width_mm"),
            metric_area_cm2=m.get("metric_area_cm2"),
            severity_classification=severity
        )
        db.add(meas)

    db.commit()
    db.refresh(new_inspection)
    new_inspection.asset_name = asset.name
    new_inspection.component_name = comp.name
    return new_inspection


@router.put("/{inspection_id}/defects/{defect_id}/verify")
def verify_defect(
    inspection_id: int,
    defect_id: int,
    verified: bool = Form(...),
    comment: Optional[str] = Form(None),
    updated_class: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    defect = db.query(DetectedDefect).filter(DetectedDefect.id == defect_id).first()
    if not defect:
        raise HTTPException(status_code=404, detail="Defect not found")

    defect.inspector_verified = verified
    if comment:
        defect.inspector_comment = comment
    if updated_class:
        defect.defect_class = updated_class

    db.commit()
    db.refresh(defect)
    return {"message": "Defect annotation successfully verified", "defect_id": defect.id, "verified": verified}
