"""HTTP endpoints for trained multi-class dam-defect segmentation models."""

import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.app.config import UPLOADS_DIR
from backend.app.services.segmentation_inference import CLASS_MAPPING, SegmentationInferenceService

router = APIRouter(prefix="/api/segmentation", tags=["Segmentation Inference"])
_service: Optional[SegmentationInferenceService] = None


def get_service() -> SegmentationInferenceService:
    global _service
    if _service is None:
        _service = SegmentationInferenceService()
    return _service


def save_upload(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "image.png").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, BMP, or TIFF image.")
    path = UPLOADS_DIR / f"segmentation_input_{uuid.uuid4().hex}{suffix}"
    try:
        with path.open("wb") as destination:
            shutil.copyfileobj(upload.file, destination)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not save uploaded image: {exc}") from exc
    return path


def run_prediction(image_path: Path, model_id: str) -> dict:
    try:
        return get_service().predict(image_path, model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/models")
def list_models():
    return {"device": str(get_service().device), "class_mapping": CLASS_MAPPING, "models": get_service().available_models()}


@router.post("/predict")
def predict(model_id: str = Form(...), file: UploadFile = File(...)):
    image_path = save_upload(file)
    return run_prediction(image_path, model_id)


@router.post("/compare")
def compare(file: UploadFile = File(...)):
    image_path = save_upload(file)
    service = get_service()
    unavailable = [model for model in service.available_models() if not model["available"]]
    if unavailable:
        names = ", ".join(model["checkpoint"] for model in unavailable)
        raise HTTPException(status_code=503, detail=f"Cannot compare until checkpoints are available: {names}")
    return {"device": str(service.device), "class_mapping": CLASS_MAPPING,
            "results": [run_prediction(image_path, model["id"]) for model in service.available_models()]}
