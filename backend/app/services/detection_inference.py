"""Inference service for the trained YOLOv8s dam-defect detector."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from backend.app.config import CHECKPOINT_DIR, UPLOADS_DIR


CHECKPOINT_FILENAME = "yolov8s_baseline_best.pt"
MODEL_ID = "yolov8s_baseline"
MODEL_NAME = "YOLOv8s"
CONFIDENCE_THRESHOLD = 0.25

# The checkpoint records generic class_0/class_1 names. The detection dataset
# registry and training data contract define their order as crack, spalling.
DATASET_CLASS_NAMES = ("crack", "spalling")


class DetectionModelUnavailable(RuntimeError):
    """The configured detector cannot be used in the current environment."""


class DetectionInferenceError(RuntimeError):
    """The loaded detector failed while processing an image."""


def resolve_class_mapping(names: Any) -> tuple[dict[int, str], dict[int, str]]:
    """Resolve checkpoint IDs using its names and the project's dataset contract."""
    if isinstance(names, dict):
        try:
            checkpoint_names = {int(class_id): str(name) for class_id, name in names.items()}
        except (TypeError, ValueError) as exc:
            raise RuntimeError("YOLO checkpoint contains invalid class IDs.") from exc
    elif isinstance(names, (list, tuple)):
        checkpoint_names = {class_id: str(name) for class_id, name in enumerate(names)}
    else:
        raise RuntimeError("YOLO checkpoint does not contain a valid class-name mapping.")

    expected_ids = set(range(len(DATASET_CLASS_NAMES)))
    if set(checkpoint_names) != expected_ids:
        raise RuntimeError(
            f"YOLO checkpoint class IDs {sorted(checkpoint_names)} do not match "
            f"the dataset IDs {sorted(expected_ids)}."
        )

    normalized_names = [checkpoint_names[class_id].strip().lower() for class_id in sorted(expected_ids)]
    expected_names = list(DATASET_CLASS_NAMES)
    generic_names = [f"class_{class_id}" for class_id in sorted(expected_ids)]
    if normalized_names == expected_names:
        class_mapping = dict(enumerate(expected_names))
    elif normalized_names == generic_names:
        class_mapping = dict(enumerate(DATASET_CLASS_NAMES))
    else:
        raise RuntimeError(
            f"YOLO checkpoint class names {normalized_names} do not match the "
            f"verified dataset order {expected_names}."
        )
    return class_mapping, checkpoint_names


class YOLODetectionService:
    """Loads YOLO once and serializes access to its shared inference predictor."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.checkpoint_path = CHECKPOINT_DIR / CHECKPOINT_FILENAME
        self._model: Any = None
        self._class_mapping: dict[int, str] | None = None
        self._checkpoint_names: dict[int, str] | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        return {
            "model_id": MODEL_ID,
            "model_name": MODEL_NAME,
            "checkpoint": CHECKPOINT_FILENAME,
            "available": self.checkpoint_path.is_file(),
            "loaded": self._model is not None,
            "device": self.device,
            "class_mapping": {str(key): value for key, value in enumerate(DATASET_CLASS_NAMES)},
            "checkpoint_class_names": (
                {str(key): value for key, value in self._checkpoint_names.items()}
                if self._checkpoint_names is not None else None
            ),
        }

    def parameter_count(self) -> int:
        model = self._load_model()
        return sum(parameter.numel() for parameter in model.model.parameters())

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"YOLO checkpoint is unavailable: {self.checkpoint_path.name}"
                )
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise DetectionModelUnavailable(
                    "Ultralytics is required for YOLO detection. Install backend requirements."
                ) from exc

            try:
                model = YOLO(str(self.checkpoint_path))
                class_mapping, checkpoint_names = resolve_class_mapping(model.names)
            except Exception as exc:
                raise DetectionModelUnavailable(
                    f"Could not load {self.checkpoint_path.name}: {exc}"
                ) from exc

            self._model = model
            self._class_mapping = class_mapping
            self._checkpoint_names = checkpoint_names
        return self._model

    def predict(
        self,
        image_path: Path,
        annotated_path: Path | None = None,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> dict[str, Any]:
        model = self._load_model()
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
        except Exception as exc:
            raise ValueError("The uploaded file is not a readable image.") from exc

        width, height = image.size
        started = time.perf_counter()
        try:
            with self._inference_lock:
                results = model.predict(
                    source=image,
                    conf=confidence_threshold,
                    device=self.device,
                    verbose=False,
                )
        except Exception as exc:
            raise DetectionInferenceError(f"YOLO inference failed: {exc}") from exc
        inference_ms = (time.perf_counter() - started) * 1000

        result = results[0]
        boxes = result.boxes
        detections = []
        annotated = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        if boxes is not None and len(boxes):
            coordinates = boxes.xyxy.cpu().tolist()
            class_ids = boxes.cls.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            for coordinates_xyxy, class_value, confidence_value in zip(
                coordinates, class_ids, confidences
            ):
                class_id = int(class_value)
                if class_id not in self._class_mapping:
                    raise RuntimeError(
                        f"YOLO returned class ID {class_id} outside the checkpoint mapping."
                    )

                x1 = max(0, min(width, int(round(coordinates_xyxy[0]))))
                y1 = max(0, min(height, int(round(coordinates_xyxy[1]))))
                x2 = max(0, min(width, int(round(coordinates_xyxy[2]))))
                y2 = max(0, min(height, int(round(coordinates_xyxy[3]))))
                if x2 <= x1 or y2 <= y1:
                    continue

                class_name = self._class_mapping[class_id]
                confidence = float(confidence_value)
                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": [
                        round(x1 / width, 6),
                        round(y1 / height, 6),
                        round(x2 / width, 6),
                        round(y2 / height, 6),
                    ],
                    "bbox_pixels": [x1, y1, x2, y2],
                })

                color = (0, 165, 255)
                label = f"{class_name}: {confidence * 100:.1f}%"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(18, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

        output_path = annotated_path or (
            UPLOADS_DIR / f"detection_{uuid.uuid4().hex}_annotated.jpg"
        )
        if not cv2.imwrite(str(output_path), annotated):
            raise OSError(f"Could not write annotated detection image to {output_path}.")

        return {
            "model_id": MODEL_ID,
            "model_name": MODEL_NAME,
            "checkpoint": CHECKPOINT_FILENAME,
            "class_mapping": {
                str(key): value for key, value in self._class_mapping.items()
            },
            "detections": detections,
            "detection_count": len(detections),
            "annotated_image_url": f"/uploads/{output_path.name}",
            "image_size": {"width": width, "height": height},
            "inference_time_ms": round(inference_ms, 2),
        }


_service: YOLODetectionService | None = None
_service_lock = threading.Lock()


def get_detection_service() -> YOLODetectionService:
    """Return one shared detection service for both API and inspection pipelines."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = YOLODetectionService()
    return _service
