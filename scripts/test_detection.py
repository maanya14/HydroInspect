"""Focused integration checks for both trained YOLO detection models."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from starlette.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.app.config import UPLOADS_DIR
from backend.app.main import app
from backend.app.services.cv_service import ComputerVisionService
from backend.app.services.detection_inference import YOLODetectionService


client = TestClient(app)


def create_test_image(directory: Path) -> Path:
    image_path = directory / "detection-smoke.jpg"
    Image.new("RGB", (640, 640), (128, 128, 128)).save(image_path)
    return image_path


def test_detection_selection_and_upload_validation() -> None:
    status = client.get("/api/detection/models")
    assert status.status_code == 200, status.text
    available_models = {model["id"]: model for model in status.json()["models"]}
    assert available_models["yolov8s_baseline"]["available"]
    assert available_models["yolodew_small_wiou"]["available"]

    before_inputs = set(UPLOADS_DIR.glob("detection_input_*.jpg"))
    generated_outputs = []
    with tempfile.TemporaryDirectory() as directory:
        image_path = create_test_image(Path(directory))
        try:
            for model_id in ("yolov8s_baseline", "yolodew_small_wiou"):
                response = client.post(
                    "/api/detection/predict",
                    data={"model_id": model_id},
                    files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")},
                )
                assert response.status_code == 200, response.text
                result = response.json()
                assert result["model_id"] == model_id
                assert isinstance(result["detections"], list)
                assert result["class_mapping"] == {"0": "crack", "1": "spalling"}
                generated_outputs.append(UPLOADS_DIR / Path(result["annotated_image_url"]).name)

            invalid_image = client.post(
                "/api/detection/predict",
                data={"model_id": "yolodew_small_wiou"},
                files={"file": ("invalid.jpg", b"not an image", "image/jpeg")},
            )
            assert invalid_image.status_code == 400

            unknown_model = client.post(
                "/api/detection/predict",
                data={"model_id": "not-a-detector"},
                files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")},
            )
            assert unknown_model.status_code == 400
        finally:
            for output in generated_outputs:
                output.unlink(missing_ok=True)
            for uploaded in set(UPLOADS_DIR.glob("detection_input_*.jpg")) - before_inputs:
                uploaded.unlink(missing_ok=True)


def test_missing_and_unloadable_checkpoints_return_service_errors() -> None:
    before_inputs = set(UPLOADS_DIR.glob("detection_input_*.jpg"))
    try:
        with tempfile.TemporaryDirectory() as directory:
            image_path = create_test_image(Path(directory))
            with patch("backend.app.services.detection_inference.CHECKPOINT_DIR", Path(directory)):
                service = YOLODetectionService()
                with patch("backend.app.routers.detection.get_detection_service", return_value=service):
                    missing = client.post(
                        "/api/detection/predict",
                        data={"model_id": "yolodew_small_wiou"},
                        files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")},
                    )
                    assert missing.status_code == 503

            service = YOLODetectionService()
            with (
                patch("backend.app.routers.detection.get_detection_service", return_value=service),
                patch("ultralytics.YOLO", side_effect=RuntimeError("simulated load failure")),
            ):
                failed = client.post(
                    "/api/detection/predict",
                    data={"model_id": "yolov8s_baseline"},
                    files={"file": (image_path.name, image_path.read_bytes(), "image/jpeg")},
                )
                assert failed.status_code == 503
    finally:
        for uploaded in set(UPLOADS_DIR.glob("detection_input_*.jpg")) - before_inputs:
            uploaded.unlink(missing_ok=True)


def test_benchmark_metric_scopes() -> None:
    response = client.get("/api/models/detection-benchmark")
    assert response.status_code == 200, response.text
    benchmark = response.json()
    assert benchmark["experiment_source"] == "experiments.json"
    baseline = next(model for model in benchmark["models"] if "dew" not in model["model_name"].lower())
    dew = next(model for model in benchmark["models"] if "dew" in model["model_name"].lower())
    assert baseline["metric_scope"] == "held_out_test"
    assert dew["metric_scope"] == "held_out_test"
    assert dew["test_images"] == 600
    assert dew["test_metrics"] == {
        "precision": 0.6984130523,
        "recall": 0.6359257547,
        "map50": 0.7013560803,
        "map50_95": 0.39938665295,
    }
    assert any(value is not None for value in dew["validation_metrics"].values())
    assert dew["validation_metrics"]["map50"] == 0.6905
    assert dew["history"]
    assert dew["training_info"]["training_config_file"] == "args.yaml"
    assert dew["training_info"]["history_file"].endswith("results.csv")
    segmentation = client.get("/api/segmentation/models")
    assert segmentation.status_code == 200
    available_segmenters = segmentation.json()["models"]
    assert len(available_segmenters) == 6
    assert all(model["available"] for model in available_segmenters)


def test_selected_model_flows_through_ai_analysis() -> None:
    with tempfile.TemporaryDirectory() as directory:
        image_path = create_test_image(Path(directory))
        result = ComputerVisionService().process_image(
            str(image_path),
            detection_model_id="yolodew_small_wiou",
        )
        assert result["localization"]["model_name"] == "YOLO-DEW"
        assert len(result["classification_results"]) == 2
        assert result["segmentation"]["model_id"] == "hybrid_cracktrnet"
        for path in (
            result["localization"]["overlay_path"],
            result["segmentation"]["mask_path"],
            result["segmentation"]["overlay_path"],
        ):
            Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    test_detection_selection_and_upload_validation()
    test_missing_and_unloadable_checkpoints_return_service_errors()
    test_benchmark_metric_scopes()
    test_selected_model_flows_through_ai_analysis()
    print("All focused detection integration checks passed.")
