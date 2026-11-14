"""HTTP endpoints for YOLOv8s dam-defect detection."""

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.app.config import UPLOADS_DIR
from backend.app.services.detection_inference import (
    DEFAULT_MODEL_ID,
    DetectionInferenceError,
    DetectionModelUnavailable,
    get_detection_service,
)


router = APIRouter(prefix="/api/detection", tags=["YOLO Defect Detection"])
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def save_upload(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "image.png").suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, BMP, or TIFF image.",
        )

    image_path = UPLOADS_DIR / f"detection_input_{uuid.uuid4().hex}{suffix}"
    try:
        with image_path.open("wb") as destination:
            shutil.copyfileobj(upload.file, destination)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save uploaded image: {exc}",
        ) from exc
    return image_path


def run_prediction(image_path: Path, model_id: str) -> dict:
    try:
        return get_detection_service().predict(image_path, model_id=model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DetectionModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except DetectionInferenceError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/models")
def detection_model_status():
    return get_detection_service().status()


@router.post("/predict")
def predict_detections(
    file: UploadFile = File(...),
    model_id: str = Form(DEFAULT_MODEL_ID),
):
    image_path = save_upload(file)
    return run_prediction(image_path, model_id)
