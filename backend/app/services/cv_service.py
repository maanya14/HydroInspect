"""Runs independent image classification, generic localization, and segmentation."""

from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from backend.app.config import CHECKPOINT_DIR, UPLOADS_DIR
from backend.app.services.measurement import DefectMeasurementEngine
from backend.app.services.segmentation_inference import SegmentationInferenceService
from backend.ml.classifier import DefectClassifier
from backend.ml.detector import DefectDetector


DEVICE = torch.device("cpu")
CLASSIFIER_DEFINITIONS = {
    "mobilenet_v3": ("MobileNetV3", "classifier_mobilenet_v3.pth"),
    "resnet18": ("ResNet18", "classifier_resnet18.pth"),
}
SEGMENTATION_MODEL_ID = "hybrid_cracktrnet"


class ComputerVisionService:
    def __init__(self):
        self.device = DEVICE
        self.image_size = 256
        self.classification_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.classifiers = self._load_classifiers()
        self.detector = self._load_detector()
        self.segmentation_service = SegmentationInferenceService()
        self.measurement_engine = DefectMeasurementEngine()

    def _load_classifiers(self) -> dict[str, dict[str, Any]]:
        loaded = {}
        for model_id, (model_name, filename) in CLASSIFIER_DEFINITIONS.items():
            checkpoint_path = CHECKPOINT_DIR / filename
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Required classifier checkpoint is unavailable: {filename}")

            try:
                payload = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                architecture = payload.get("architecture") if isinstance(payload, dict) else None
                if architecture and architecture != model_id:
                    raise RuntimeError(
                        f"{filename} contains a {architecture} checkpoint, expected {model_id}."
                    )
                state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
                model = DefectClassifier(
                    architecture=model_id,
                    num_classes=2,
                    pretrained=False,
                ).to(self.device)
                model.load_state_dict(state_dict, strict=True)
                model.eval()
                threshold = float(payload.get("best_validation", {}).get("crack_threshold", 0.5))
            except Exception as exc:
                raise RuntimeError(f"Could not load classifier checkpoint {filename}: {exc}") from exc

            loaded[model_id] = {
                "name": model_name,
                "model": model,
                "crack_threshold": threshold,
            }
        return loaded

    def _load_detector(self) -> DefectDetector:
        checkpoint_path = CHECKPOINT_DIR / "detector_fpn.pth"
        if not checkpoint_path.is_file():
            raise FileNotFoundError("Required detector checkpoint is unavailable: detector_fpn.pth")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            model = DefectDetector(num_classes=2, pretrained=False).to(self.device)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
        except Exception as exc:
            raise RuntimeError(f"Could not load detector checkpoint detector_fpn.pth: {exc}") from exc
        return model

    def process_image(
        self,
        image_path: str,
        scale_mm_per_pixel: Optional[float] = None,
    ) -> Dict[str, Any]:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found at {path}")

        image = Image.open(path).convert("RGB")
        original_width, original_height = image.size

        # Each stage receives the same source image and runs without using
        # another stage's class decision, boxes, or mask as a gate.
        classification_tensor = self.classification_transform(image).unsqueeze(0).to(self.device)
        classification_results = []
        with torch.inference_mode():
            for model_id, definition in self.classifiers.items():
                probabilities = definition["model"](classification_tensor).softmax(dim=1)[0]
                crack_probability = float(probabilities[0].item())
                no_crack_probability = float(probabilities[1].item())
                threshold = definition["crack_threshold"]
                predicted_class = "CRACK" if crack_probability >= threshold else "NO_CRACK"
                confidence = crack_probability if predicted_class == "CRACK" else no_crack_probability
                classification_results.append({
                    "model_id": model_id,
                    "model_name": definition["name"],
                    "predicted_class": predicted_class,
                    "confidence": round(confidence, 4),
                    "crack_probability": round(crack_probability, 4),
                    "no_crack_probability": round(no_crack_probability, 4),
                    "crack_threshold": threshold,
                })

        detector_image = image.resize(
            (self.image_size, self.image_size),
            Image.Resampling.BILINEAR,
        )
        detector_tensor = transforms.ToTensor()(detector_image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            raw_detections = self.detector.predict_boxes(detector_tensor, score_thresh=0.25)[0]

        detections = []
        localization_overlay = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        for detection in raw_detections:
            bbox = [max(0.0, min(1.0, float(value))) for value in detection["bbox"]]
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            pixel_bbox = [
                round(bbox[0] * original_width),
                round(bbox[1] * original_height),
                round(bbox[2] * original_width),
                round(bbox[3] * original_height),
            ]
            confidence = float(detection["confidence"])
            detections.append({
                "class_name": "DEFECT",
                "confidence": round(confidence, 4),
                "bbox": bbox,
                "bbox_pixels": pixel_bbox,
            })
            x1, y1, x2, y2 = pixel_bbox
            cv2.rectangle(localization_overlay, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(
                localization_overlay,
                f"DEFECT: {confidence * 100:.1f}%",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
            )

        localization_path = UPLOADS_DIR / f"{path.stem}_localization.jpg"
        if not cv2.imwrite(str(localization_path), localization_overlay):
            raise OSError(f"Could not write localization overlay to {localization_path}")

        segmentation_prediction = self.segmentation_service.predict(path, SEGMENTATION_MODEL_ID)
        mask_path = UPLOADS_DIR / Path(segmentation_prediction["mask_url"]).name
        mask_rgb = np.asarray(Image.open(mask_path).convert("RGB"))
        defect_mask = (np.any(mask_rgb != 0, axis=2).astype(np.uint8) * 255)
        measurements = self.measurement_engine.measure_defect_mask(
            defect_mask,
            scale_mm_per_pixel,
            "defect",
        )

        mobile_result = next(
            result for result in classification_results if result["model_id"] == "mobilenet_v3"
        )
        has_visible_defect = mobile_result["predicted_class"] == "CRACK"
        is_uncertain = any(
            0.4 < result["crack_probability"] < 0.6
            for result in classification_results
        )

        return {
            "classification_results": classification_results,
            "classification": {
                "has_visible_defect": has_visible_defect,
                "crack_probability": mobile_result["crack_probability"],
                "non_crack_probability": mobile_result["no_crack_probability"],
                "confidence": mobile_result["confidence"],
                "predicted_class": mobile_result["predicted_class"],
            },
            "image_size": {"width": original_width, "height": original_height},
            "detections": detections,
            "localization": {
                "model_name": "FPN Defect Detector",
                "overlay_path": str(localization_path),
                "overlay_url": f"/uploads/{localization_path.name}",
            },
            "segmentation": {
                **segmentation_prediction,
                "mask_path": str(mask_path),
                "overlay_path": str(UPLOADS_DIR / Path(segmentation_prediction["overlay_url"]).name),
                "measurements": measurements,
            },
            "uncertainty": {
                "confidence_score": mobile_result["confidence"],
                "is_uncertain": is_uncertain,
                "note": "Low classification confidence flagged for manual review" if is_uncertain else "Classification completed",
            },
        }
