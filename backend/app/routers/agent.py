"""
HydroInspect - Agentic Inspection Copilot Router
Orchestrates 9 deterministic tools to deliver multi-source infrastructure intelligence.
"""

import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from backend.app.config import ROOT_DIR, UPLOADS_DIR
BASE_DIR = ROOT_DIR
from backend.app.database import get_db
from backend.app.models.entities import (
    Asset, Component, Inspection, InspectionImage
)
from backend.app.schemas.schemas import AgentQueryRequest, AgentResponse
from backend.app.services.agent_service import AgenticInspectionCopilot
from backend.app.services.inspection_persistence import persist_cv_results
from backend.app.routers.rag import get_rag_service
from backend.app.routers.inspections import get_cv_service

router = APIRouter(prefix="/api/agent", tags=["Agentic Inspection Copilot"])


@router.post("/query", response_model=AgentResponse)
def query_agentic_copilot(
    req: AgentQueryRequest,
    db: Session = Depends(get_db),
    cv=Depends(get_cv_service),
    rag=Depends(get_rag_service)
):
    copilot = AgenticInspectionCopilot(
        db_session=db,
        cv_service=cv,
        rag_service=rag
    )

    result = copilot.execute_workflow(
        user_query=req.query,
        asset_id=req.asset_id,
        component_id=req.component_id,
        inspection_id=req.inspection_id
    )

    return result


@router.post("/upload-and-analyze", response_model=AgentResponse)
async def upload_and_analyze_with_copilot(
    file: UploadFile = File(...),
    query: Optional[str] = Form(None),
    asset_id: Optional[int] = Form(None),
    component_id: Optional[int] = Form(None),
    scale_mm_per_pixel: Optional[float] = Form(0.45),
    db: Session = Depends(get_db),
    cv=Depends(get_cv_service),
    rag=Depends(get_rag_service)
):
    """
    Direct Copilot Evidence Pipeline:
    Uploads an image, classifies crack vs non-crack, detects defect bounding boxes,
    generates pixel segmentation masks & measurements, persists auditable records,
    and runs the RAG agent to retrieve statutory CWC / DRIP safety guidelines.
    """
    # Pick or verify asset & component
    if not asset_id:
        first_asset = db.query(Asset).first()
        if not first_asset:
            raise HTTPException(status_code=400, detail="No dam assets registered in database.")
        asset_id = first_asset.id
        asset = first_asset
    else:
        asset = db.query(Asset).filter(Asset.id == asset_id).first()
        if not asset:
            raise HTTPException(status_code=404, detail="Asset not found")

    if not component_id:
        first_comp = db.query(Component).filter(Component.asset_id == asset_id).first()
        if not first_comp:
            raise HTTPException(status_code=400, detail="No components registered for this asset.")
        component_id = first_comp.id
        comp = first_comp
    else:
        comp = db.query(Component).filter(Component.id == component_id).first()
        if not comp:
            raise HTTPException(status_code=404, detail="Component not found")

    # Save uploaded file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_filename = f"{asset.name.replace(' ', '_')}_{comp.identifier_code}_{timestamp}_{file.filename}"
    saved_path = UPLOADS_DIR / clean_filename

    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run each vision stage independently on the uploaded image.
    try:
        cv_result = cv.process_image(
            image_path=str(saved_path),
            scale_mm_per_pixel=scale_mm_per_pixel
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Computer Vision inference error: {str(e)}")

    date_str = datetime.now().strftime("%Y-%m-%d")

    # Create Inspection
    new_inspection = Inspection(
        asset_id=asset_id,
        component_id=component_id,
        inspector_id=1,
        inspection_date=date_str,
        inspection_cycle="Special AI Patrol",
        status="completed" if not cv_result["uncertainty"]["is_uncertain"] else "pending_review",
        notes=f"AI Copilot auto-analyzed upload: {file.filename}"
    )
    db.add(new_inspection)
    db.flush()

    # Create InspectionImage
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

    # Now execute Copilot agent workflow with RAG retrieval on persisted evidence
    user_q = query.strip() if query and query.strip() else "Analyze the concrete dam image for surface cracks and provide regulatory safety guidance."
    copilot = AgenticInspectionCopilot(
        db_session=db,
        cv_service=cv,
        rag_service=rag
    )

    result = copilot.execute_workflow(
        user_query=user_q,
        asset_id=asset_id,
        component_id=component_id,
        inspection_id=new_inspection.id
    )

    return result


@router.get("/tools")
def list_available_tools():
    copilot = AgenticInspectionCopilot()
    return {"tools": copilot.tools_schema}
