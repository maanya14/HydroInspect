"""Persist independent outputs from the image-analysis stages."""

from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from backend.app.config import ROOT_DIR
from backend.app.models.entities import (
    DetectedDefect,
    ImageSegmentation,
    InspectionImage,
    VisionAnalysis,
    VisionClassification,
)


def _relative_path(path: str) -> str:
    return str(Path(path).resolve().relative_to(ROOT_DIR.resolve()))


def persist_cv_results(db: Session, image: InspectionImage, result: dict[str, Any]) -> None:
    classifications = result["classification_results"]
    mobile = next(item for item in classifications if item["model_id"] == "mobilenet_v3")
    segmentation = result["segmentation"]

    db.add(VisionAnalysis(
        image_id=image.id,
        classifier_model=mobile["model_name"],
        crack_probability=mobile["crack_probability"],
        non_crack_probability=mobile["no_crack_probability"],
        has_visible_defect=result["classification"]["has_visible_defect"],
        detector_model=result["localization"]["model_name"],
        segmenter_model=segmentation["model_name"],
        pipeline_status="completed",
    ))

    for prediction in classifications:
        db.add(VisionClassification(
            image_id=image.id,
            model_id=prediction["model_id"],
            model_name=prediction["model_name"],
            predicted_class=prediction["predicted_class"],
            confidence=prediction["confidence"],
            crack_probability=prediction["crack_probability"],
            no_crack_probability=prediction["no_crack_probability"],
            crack_threshold=prediction["crack_threshold"],
        ))

    counts = segmentation["class_pixel_counts"]
    db.add(ImageSegmentation(
        image_id=image.id,
        model_id=segmentation["model_id"],
        model_name=segmentation["model_name"],
        localization_overlay_path=_relative_path(result["localization"]["overlay_path"]),
        mask_path=_relative_path(segmentation["mask_path"]),
        overlay_path=_relative_path(segmentation["overlay_path"]),
        pixel_count=counts["crack"] + counts["spalling"],
        defect_percentages=segmentation["defect_percentages"],
        class_pixel_counts=counts,
        measurements=segmentation["measurements"],
        inference_time_ms=segmentation["inference_time_ms"],
        image_size=segmentation["image_size"],
    ))

    for detection in result["detections"]:
        db.add(DetectedDefect(
            image_id=image.id,
            defect_class="DEFECT",
            confidence=detection["confidence"],
            bbox_xmin=detection["bbox"][0],
            bbox_ymin=detection["bbox"][1],
            bbox_xmax=detection["bbox"][2],
            bbox_ymax=detection["bbox"][3],
            model_version="DefectDetector-FPN generic localization",
            inspector_verified=False,
        ))
