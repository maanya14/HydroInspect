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
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from backend.app.config import ROOT_DIR, UPLOADS_DIR
from backend.app.database import get_db
from backend.app.models.entities import (
    Inspection, InspectionImage, DetectedDefect, InspectionComparison, Asset, Component, User
)
from backend.app.schemas.schemas import InspectionResponse, DefectResponse
from backend.app.services.cv_service import ComputerVisionService
from backend.app.services.detection_inference import (
    DEFAULT_MODEL_ID,
    DetectionModelUnavailable,
)
from backend.app.services.inspection_persistence import persist_cv_results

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


@router.delete("/{inspection_id}")
def delete_inspection(inspection_id: int, db: Session = Depends(get_db)):
    inspection = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not inspection:
        raise HTTPException(status_code=404, detail="Inspection record not found")

    upload_files = set()
    for image in inspection.images:
        if image.file_path:
            upload_files.add(image.file_path)
            image_path = Path(image.file_path)
            upload_files.add(str(image_path.with_name(f"{image_path.stem}_mask.png")))
            upload_files.add(str(image_path.with_name(f"{image_path.stem}_overlay.jpg")))
            upload_files.add(str(image_path.with_name(f"{image_path.stem}_localization.jpg")))
        if image.segmentation_result:
            upload_files.add(image.segmentation_result.mask_path)
            upload_files.add(image.segmentation_result.overlay_path)
        if image.thumbnail_path:
            upload_files.add(image.thumbnail_path)
        for defect in image.defects:
            if defect.segmentation:
                if defect.segmentation.mask_path:
                    upload_files.add(defect.segmentation.mask_path)
                if defect.segmentation.overlay_path:
                    upload_files.add(defect.segmentation.overlay_path)

    for report in inspection.reports:
        if report.file_path:
            upload_files.add(report.file_path)

    comparisons = db.query(InspectionComparison).filter(
        (InspectionComparison.ref_inspection_id == inspection_id)
        | (InspectionComparison.target_inspection_id == inspection_id)
    ).all()
    for comparison in comparisons:
        if comparison.diff_mask_path:
            upload_files.add(comparison.diff_mask_path)
        if comparison.aligned_image_path:
            upload_files.add(comparison.aligned_image_path)
        db.delete(comparison)

    db.delete(inspection)
    db.commit()

    uploads_root = UPLOADS_DIR.resolve()
    try:
        for stored_path in upload_files:
            path = (BASE_DIR / stored_path).resolve()
            try:
                path.relative_to(uploads_root)
            except ValueError:
                continue
            if path.is_file():
                path.unlink()
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inspection was deleted, but an associated upload file could not be removed: {exc}",
        ) from exc

    return {"message": f"Inspection {inspection_id} deleted"}


@router.post("/upload", response_model=InspectionResponse, status_code=status.HTTP_201_CREATED)
async def upload_and_inspect(
    asset_id: int = Form(...),
    component_id: int = Form(...),
    inspector_id: Optional[int] = Form(1),
    inspection_date: Optional[str] = Form(None),
    inspection_cycle: Optional[str] = Form("Pre-Monsoon"),
    notes: Optional[str] = Form(None),
    scale_mm_per_pixel: Optional[float] = Form(None),
    detection_model_id: str = Form(DEFAULT_MODEL_ID),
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
    saved_path = UPLOADS_DIR / clean_filename

    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        with Image.open(saved_path) as uploaded_image:
            uploaded_image.verify()
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable image.") from e

    # Run Multi-Stage Computer Vision & Quantification Pipeline
    try:
        cv_result = cv.process_image(
            image_path=str(saved_path),
            scale_mm_per_pixel=scale_mm_per_pixel,
            detection_model_id=detection_model_id,
        )
    except (FileNotFoundError, DetectionModelUnavailable) as e:
        raise HTTPException(status_code=503, detail=f"Computer Vision model unavailable: {e}") from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid inspection image or model selection: {e}") from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Computer Vision inference error: {e}") from e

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
        width=cv_result.get("image_size", {}).get("width", 640),
        height=cv_result.get("image_size", {}).get("height", 640),
        is_calibrated=scale_mm_per_pixel is not None and scale_mm_per_pixel > 0,
        scale_mm_per_pixel=scale_mm_per_pixel
    )
    db.add(new_img)
    db.flush()

    persist_cv_results(db, new_img, cv_result)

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
