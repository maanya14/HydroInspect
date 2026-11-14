"""
HydroInspect - Research Evaluation & Model Benchmarks Router
Serves empirical experimental metrics, cross-architecture comparisons,
and dataset registry metadata for academic review and ablation studies.
"""

import os
import json
import math
import re
import csv
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.app.config import ROOT_DIR, BACKEND_DIR, CHECKPOINT_DIR, DATASETS_DIR
from backend.app.services.detection_inference import get_detection_service

router = APIRouter(prefix="/api/models", tags=["Research & Model Evaluation"])

EXPERIMENTS_FILE = BACKEND_DIR / "ml" / "experiments.json"
CHECKPOINT_EXPERIMENTS_FILE = BACKEND_DIR / "ml" / "checkpoints" / "experiments.json"
HISTORY_DIR = BACKEND_DIR / "ml" / "checkpoints"
DATASET_REG_FILE = DATASETS_DIR / "dataset_registry.json"
CLASSIFICATION_CHECKPOINTS = {
    "mobilenet_v3": ("MobileNetV3", "classifier_mobilenet_v3.pth"),
    "resnet18": ("ResNet18", "classifier_resnet18.pth"),
    "efficientnet_b0": ("EfficientNet-B0", "classifier_efficientnet_b0.pth"),
}
LEGACY_DETECTION_EXPERIMENT_FILE = BACKEND_DIR / "ml" / "experiments_detection_yolov8s.json"
DETECTION_METRICS_FILE = HISTORY_DIR / "detection_test_metrics_yolov8s.json"
DETECTION_HISTORY_FILE = HISTORY_DIR / "history_detection_yolov8s.json"
DETECTION_RESULTS_DIR = BACKEND_DIR / "ml" / "detection results"
LEGACY_DETECTION_RESULTS_DIR = BACKEND_DIR / "ml" / "detection_runs"
DETECTION_VISUALIZATIONS = {
    "confusion_matrix": ("Confusion matrix", ("confusion_matrix.png",)),
    "normalized_confusion_matrix": (
        "Normalized confusion matrix",
        ("confusion_matrix_normalized.png",),
    ),
    "precision_recall_curve": ("Precision-Recall curve", ("BoxPR_curve.png", "PR_curve.png")),
    "f1_confidence_curve": ("F1-Confidence curve", ("BoxF1_curve.png", "F1_curve.png")),
    "precision_confidence_curve": ("Precision-Confidence curve", ("BoxP_curve.png", "P_curve.png")),
    "recall_confidence_curve": ("Recall-Confidence curve", ("BoxR_curve.png", "R_curve.png")),
}
DETECTION_METRIC_KEYS = {
    "precision": ("precision_macro", "precision"),
    "recall": ("recall_macro", "recall"),
    "map50": ("map50", "mAP50"),
    "map50_95": ("map50_95", "mAP50_95", "mAP50-95"),
}


def _read_optional_json(path: Path):
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read detection benchmark data {path.name}: {exc}",
        ) from exc


def _is_detection_experiment(row):
    task = str(row.get("task", "")).lower()
    model_name = str(row.get("model_name", "")).lower()
    architecture = str(row.get("architecture", "")).lower()
    return (
        task in {"detection", "object_detection"}
        or "yolo" in model_name
        or "yolo" in architecture
    )


def _detection_records(payload):
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = payload.get("experiments") or payload.get("results")
        if not isinstance(rows, list):
            rows = [payload] if _is_detection_experiment(payload) else []
    else:
        rows = []
    return [row for row in rows if isinstance(row, dict) and _is_detection_experiment(row)]


def _detection_experiment_records():
    for path in (EXPERIMENTS_FILE, LEGACY_DETECTION_EXPERIMENT_FILE):
        payload = _read_optional_json(path)
        if payload is None:
            continue
        rows = _detection_records(payload)
        if rows:
            return rows, path.name
    return [], None


def _number_from(source, keys):
    if not isinstance(source, dict):
        return None
    for key in keys:
        value = source.get(key)
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                continue
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return None


def _normalized_detection_metrics(source):
    return {
        metric: _number_from(source, keys)
        for metric, keys in DETECTION_METRIC_KEYS.items()
    }


def _metric_scope(source, fallback=None):
    if isinstance(source, dict):
        split = str(source.get("split", "")).lower()
        if split in {"held_out_test", "test", "held-out test"}:
            return "held_out_test"
    return fallback


def _slug(value):
    return re.sub(r"[^a-z0-9_-]+", "_", str(value).lower()).strip("_") or "model"


def _model_result_directories(record):
    directories = [DETECTION_RESULTS_DIR, LEGACY_DETECTION_RESULTS_DIR]
    for key in ("run_directory", "results_directory", "evaluation_directory"):
        value = record.get(key)
        if not isinstance(value, str) or not value:
            continue
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = ROOT_DIR / candidate
        candidate = candidate.resolve()
        if candidate.is_dir() and candidate.is_relative_to(ROOT_DIR.resolve()):
            directories.append(candidate)

    checkpoint_file = record.get("checkpoint_file")
    if isinstance(checkpoint_file, str) and checkpoint_file:
        candidate = Path(checkpoint_file)
        if not candidate.is_absolute():
            candidate = ROOT_DIR / candidate
        candidate = candidate.resolve()
        if (
            candidate.is_file()
            and candidate.is_relative_to(DETECTION_RESULTS_DIR.resolve())
        ):
            directories.append(candidate.parent.parent)

    unique = []
    for directory in directories:
        resolved = directory.resolve()
        if resolved.is_dir() and resolved not in unique:
            unique.append(resolved)
    return unique


def _find_detection_plot(record, visualization_id):
    _, filenames = DETECTION_VISUALIZATIONS[visualization_id]
    for directory in _model_result_directories(record):
        for filename in filenames:
            candidates = sorted(directory.rglob(filename))
            if candidates:
                return candidates[0]
    return None


def _history_points(payload):
    if isinstance(payload, list):
        raw_history = payload
    elif isinstance(payload, dict):
        raw_history = payload.get("history", [])
    else:
        raw_history = []

    points = []
    for row in raw_history:
        if not isinstance(row, dict):
            continue
        epoch = _number_from(row, ("epoch",))
        if epoch is None:
            continue
        points.append({
            "epoch": epoch,
            "train_box_loss": _number_from(row, ("train/box_loss",)),
            "train_classification_loss": _number_from(row, ("train/cls_loss",)),
            "train_dfl_loss": _number_from(row, ("train/dfl_loss",)),
            "validation_box_loss": _number_from(row, ("val/box_loss",)),
            "validation_classification_loss": _number_from(row, ("val/cls_loss",)),
            "validation_dfl_loss": _number_from(row, ("val/dfl_loss",)),
            "precision": _number_from(row, ("metrics/precision(B)",)),
            "recall": _number_from(row, ("metrics/recall(B)",)),
            "map50": _number_from(row, ("metrics/mAP50(B)",)),
            "map50_95": _number_from(row, ("metrics/mAP50-95(B)",)),
        })
    return points


def _validation_metrics(record, history):
    source = record.get("validation_metrics") or record.get("best_validation")
    if isinstance(source, dict) and source:
        return _normalized_detection_metrics(source), source.get("epoch")

    if not history:
        return None, None
    best = max(
        history,
        key=lambda row: row["map50_95"] if row["map50_95"] is not None else -1,
    )
    return {
        "precision": best["precision"],
        "recall": best["recall"],
        "map50": best["map50"],
        "map50_95": best["map50_95"],
    }, best["epoch"]


def _record_data_file(record, field):
    value = record.get(field)
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    candidates = [path] if path.is_absolute() else [
        ROOT_DIR / path,
        BACKEND_DIR / "ml" / path,
        HISTORY_DIR / path.name,
        DETECTION_RESULTS_DIR / path.name,
    ]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file() and resolved.is_relative_to(ROOT_DIR.resolve()):
            return resolved
    return None


def _record_history(record, is_yolov8s_baseline):
    history_path = _record_data_file(record, "history_file")
    if history_path is not None:
        if history_path.suffix.lower() == ".csv":
            try:
                with history_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    return _history_points(list(csv.DictReader(handle))), history_path
            except OSError as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Could not read detection history {history_path.name}: {exc}",
                ) from exc
        payload = _read_optional_json(history_path)
        return _history_points(payload), history_path

    if is_yolov8s_baseline:
        payload = _read_optional_json(DETECTION_HISTORY_FILE)
        return _history_points(payload), DETECTION_HISTORY_FILE if payload is not None else None
    return [], None


def _checkpoint_available(checkpoint_file):
    if not isinstance(checkpoint_file, str) or not checkpoint_file:
        return False
    path = Path(checkpoint_file)
    candidates = [path] if path.is_absolute() else [ROOT_DIR / path]
    candidates.append(CHECKPOINT_DIR / path.name)
    return any(candidate.is_file() for candidate in candidates)


def _build_detection_benchmark(load_parameters=True):
    records, experiment_source = _detection_experiment_records()
    test_metrics_file = (
        _read_optional_json(DETECTION_METRICS_FILE)
        if experiment_source != EXPERIMENTS_FILE.name
        else None
    )
    models = []
    used_ids = set()

    for index, record in enumerate(records):
        name = str(record.get("display_name") or record.get("model_name") or "Detection model")
        architecture = str(record.get("architecture") or name)
        model_text = f"{name} {architecture}".lower()
        is_yolov8s_baseline = "yolo" in model_text and "dew" not in model_text
        is_yolodew = "dew" in model_text
        inference_model_id = (
            "yolodew_small_wiou" if is_yolodew else "yolov8s_baseline"
        )
        model_id = _slug(record.get("architecture") or record.get("model_name") or f"model_{index + 1}")
        if model_id in used_ids:
            model_id = f"{model_id}_{index + 1}"
        used_ids.add(model_id)

        model_history, history_path = _record_history(record, is_yolov8s_baseline)
        test_source = record.get("test_metrics")
        if (
            is_yolov8s_baseline
            and isinstance(test_metrics_file, dict)
            and not isinstance(test_source, dict)
        ):
            test_source = test_metrics_file
        if not isinstance(test_source, dict):
            test_source = record

        checkpoint_file = (
            record.get("checkpoint_file")
            or record.get("checkpoint")
            or (test_metrics_file or {}).get("checkpoint")
        )
        recorded_parameters = _number_from(record, ("parameters", "parameter_count", "params"))
        parameters = int(recorded_parameters) if recorded_parameters is not None else None
        parameter_message = None
        if parameters is None and (is_yolov8s_baseline or is_yolodew) and load_parameters:
            if _checkpoint_available(checkpoint_file):
                try:
                    parameters = get_detection_service().parameter_count(inference_model_id)
                except (FileNotFoundError, RuntimeError) as exc:
                    parameter_message = str(exc)
            else:
                parameter_message = f"The {name} checkpoint is unavailable."
        elif parameters is None:
            parameter_message = "Parameter count was not recorded for this experiment."

        metrics = _normalized_detection_metrics(test_source)
        scope = _metric_scope(test_source, record.get("metric_scope"))
        if isinstance(test_source, dict) and (
            test_source.get("split") == "held_out_test"
            or (
                record.get("metric_scope") == "held_out_test"
                and any(value is not None for value in metrics.values())
            )
        ):
            scope = "held_out_test"

        validation_metrics, validation_epoch = _validation_metrics(record, model_history)
        epochs = _number_from(record, ("epochs_completed", "epochs_requested", "epochs"))
        if epochs is None and model_history:
            epochs = float(len(model_history))
        training_time = _number_from(
            test_source,
            ("training_time_seconds", "training_time_s"),
        )
        if training_time is None:
            training_time = _number_from(record, ("training_time_s", "training_time_seconds"))
        training_info = {
            "dataset": record.get("dataset"),
            "image_size": _number_from(record, ("image_size", "imgsz")),
            "batch_size": _number_from(record, ("batch_size", "batch")),
            "optimizer": record.get("optimizer"),
            "seed": _number_from(record, ("seed",)),
            "training_config_file": record.get("training_config_file"),
            "history_file": str(history_path.relative_to(ROOT_DIR)) if history_path else record.get("history_file"),
        }

        visualizations = {}
        for visualization_id, (title, _) in DETECTION_VISUALIZATIONS.items():
            plot = _find_detection_plot(record, visualization_id)
            visualizations[visualization_id] = {
                "title": title,
                "available": plot is not None,
                "url": (
                    f"/api/models/detection-benchmark/visualizations/{model_id}/{visualization_id}"
                    if plot is not None else None
                ),
                "message": None if plot is not None else (
                    f"No saved {title.lower()} image was found in the local detection results directory."
                ),
            }

        models.append({
            "id": model_id,
            "model_name": name,
            "architecture": architecture,
            "parameters": parameters,
            "parameter_message": parameter_message,
            "test_metrics": metrics,
            "metric_scope": scope,
            "test_images": _number_from(test_source, ("test_images",))
                or _number_from(record, ("test_images",)),
            "split_fingerprint_sha256": (
                test_source.get("split_fingerprint_sha256")
                if isinstance(test_source, dict)
                else record.get("split_fingerprint_sha256")
            ),
            "training_epochs": int(epochs) if epochs is not None else None,
            "training_time_s": training_time,
            "checkpoint_file": checkpoint_file,
            "checkpoint_available": _checkpoint_available(checkpoint_file),
            "training_info": training_info,
            "validation_metrics": validation_metrics,
            "validation_epoch": validation_epoch,
            "history": model_history,
            "visualizations": visualizations,
        })

    comparison = _detection_comparison(models)
    dew_record = next(
        (row for row in records if "dew" in str(row.get("model_name", "")).lower()),
        {},
    )
    source_files = {
        "experiments_detection_yolov8s.json": {
            "available": LEGACY_DETECTION_EXPERIMENT_FILE.is_file(),
            "used": experiment_source == LEGACY_DETECTION_EXPERIMENT_FILE.name,
        },
        "experiments.json": {
            "available": EXPERIMENTS_FILE.is_file(),
            "used": experiment_source == EXPERIMENTS_FILE.name,
        },
        "detection_test_metrics_yolov8s.json": {
            "available": DETECTION_METRICS_FILE.is_file(),
        },
        "history_detection_yolov8s.json": {
            "available": DETECTION_HISTORY_FILE.is_file(),
        },
        "detection_results_directory": {
            "available": DETECTION_RESULTS_DIR.is_dir(),
            "path": str(DETECTION_RESULTS_DIR.relative_to(ROOT_DIR)),
        },
        "yolodew_training_config": {
            "available": _record_data_file(dew_record, "training_config_file") is not None,
        },
        "yolodew_training_history": {
            "available": bool(next(
                (model["history"] for model in models if "dew" in model["model_name"].lower()),
                [],
            )),
        },
    }
    return {
        "models": models,
        "comparison": comparison,
        "experiment_source": experiment_source,
        "source_files": source_files,
        "message": None if models else "No detection experiment records are available.",
    }


def _detection_comparison(models):
    baseline = next(
        (model for model in models if "yolo" in model["model_name"].lower() and "dew" not in model["model_name"].lower()),
        None,
    )
    dew = next(
        (model for model in models if "dew" in f"{model['model_name']} {model['architecture']}".lower()),
        None,
    )
    if baseline is None or dew is None:
        return {
            "comparable": False,
            "reason": "A YOLO-DEW experiment with held-out test results is not available, so improvement over YOLOv8s cannot be determined.",
            "winners": {},
        }
    if (
        baseline["metric_scope"] != "held_out_test"
        or dew["metric_scope"] != "held_out_test"
        or not baseline["split_fingerprint_sha256"]
        or baseline["split_fingerprint_sha256"] != dew["split_fingerprint_sha256"]
        or baseline["test_images"] != dew["test_images"]
    ):
        return {
            "comparable": False,
            "reason": "The models do not have verified held-out metrics on the same test split, so no direct performance comparison is reported.",
            "winners": {},
        }

    winners = {}
    metric_names = {
        "precision": "Precision",
        "recall": "Recall",
        "map50": "mAP@50",
        "map50_95": "mAP@50-95",
    }
    for key, title in metric_names.items():
        values = [
            (model["id"], model["test_metrics"].get(key))
            for model in (baseline, dew)
            if model["test_metrics"].get(key) is not None
        ]
        if values:
            best_value = max(value for _, value in values)
            winners[key] = {
                "title": title,
                "model_ids": [model_id for model_id, value in values if value == best_value],
            }
    return {
        "comparable": True,
        "reason": "YOLOv8s and YOLO-DEW use the same verified held-out test split.",
        "winners": winners,
    }


def _as_percent(value):
    """Training stores segmentation scores as 0..1; UI presents percentages."""
    return round(float(value) * 100, 2) if value is not None else None


def _latest_segmentation_experiments():
    """Build rows from the best recorded validation epoch of each trained model."""
    if not CHECKPOINT_EXPERIMENTS_FILE.exists():
        return []
    with open(CHECKPOINT_EXPERIMENTS_FILE, "r") as f:
        data = json.load(f)
    rows = [row for row in data.get("experiments", []) if row.get("task") == "segmentation"]
    normalized = []
    for row in rows:
        model_id = row.get("model_name")
        history_file = HISTORY_DIR / f"history_{model_id}.json"
        if not history_file.exists():
            continue
        with open(history_file, "r") as history_handle:
            history = json.load(history_handle)
        if not history:
            continue
        # Checkpoints are saved when this exact validation metric improves.
        best = max(history, key=lambda epoch: epoch["val_defect_mIoU"])
        normalized.append({
            **row,
            "architecture": model_id,
            "model_name": model_id,
            "mIoU": _as_percent(best["val_defect_mIoU"]),
            "dice_coefficient": _as_percent(best["val_mean_dice"]),
            "best_epoch": best["epoch"],
            "train_loss": round(float(best["train_loss"]), 4),
            # No precision/recall values are recorded in training history.
            "pixel_precision": None,
            "pixel_recall": None,
        })
    return normalized


def _dashboard_row(experiment):
    """Flatten schema-v2 runs without confusing validation and held-out test data."""
    row = dict(experiment)
    test = row.get("test_metrics", {})
    validation = row.get("best_validation", {})
    if row.get("task") == "segmentation":
        row.update({
            "mIoU": _as_percent(test.get("defect_mIoU")),
            "dice_coefficient": _as_percent(test.get("mean_dice")),
            "best_validation_defect_mIoU": _as_percent(validation.get("defect_mIoU")),
            "best_validation_dice": _as_percent(validation.get("mean_dice")),
            "best_epoch": validation.get("epoch"),
            "per_class": test.get("per_class", []),
            "metric_scope": "held_out_test",
        })
    elif row.get("task") == "classification":
        row.update({
            **test,
            "accuracy": _as_percent(test.get("accuracy")),
            "precision": _as_percent(test.get("precision")),
            "recall": _as_percent(test.get("recall")),
            "f1_score": _as_percent(test.get("f1_score")),
            "best_epoch": validation.get("epoch"),
            "metric_scope": "held_out_test",
        })
    return row


def _classification_checkpoint_rows(experiments):
    """Show real classifier checkpoints when no held-out run was saved.

    Checkpoints do not contain sufficient data to derive accuracy, precision,
    recall, or F1.  Those fields intentionally remain absent until evaluation.
    """
    present = {
        row.get("architecture") or row.get("model_name")
        for row in experiments if row.get("task") == "classification"
    }
    rows = []
    for architecture, (name, filename) in CLASSIFICATION_CHECKPOINTS.items():
        checkpoint = BACKEND_DIR / "ml" / "checkpoints" / filename
        if architecture not in present and checkpoint.is_file():
            hist_name = "mobilenet" if "mobilenet" in architecture else "resnet18"
            hist_path = HISTORY_DIR / f"history_classification_{hist_name}.json"
            row_data = {
                "model_name": name,
                "architecture": architecture,
                "task": "classification",
                "checkpoint_file": filename,
                "training_time_s": None,
                "metric_scope": "checkpoint_available_metrics_not_recorded",
            }
            if hist_path.is_file():
                try:
                    with open(hist_path, "r") as hf:
                        hdata = json.load(hf)
                    if hdata:
                        best_ep = max(hdata, key=lambda x: x.get("f1_score", 0))
                        row_data.update({
                            "accuracy": _as_percent(best_ep.get("accuracy")),
                            "precision": _as_percent(best_ep.get("precision")),
                            "recall": _as_percent(best_ep.get("recall")),
                            "f1_score": _as_percent(best_ep.get("f1_score")),
                            "best_epoch": best_ep.get("epoch"),
                            "metric_scope": "validation_history",
                        })
                except Exception:
                    pass
            rows.append(row_data)
    return rows


@router.get("/experiments")
def get_model_experiments():
    if not EXPERIMENTS_FILE.exists():
        return {
            "evaluation_timestamp": "2026-11-01",
            "total_experiments": 0,
            "experiments": [],
            "message": "Model training/evaluation pipeline is currently in progress."
        }

    with open(EXPERIMENTS_FILE, "r") as f:
        data = json.load(f)

    # Team-merged results use ``schema_version``; the local training CLI uses
    # ``results_schema_version``.  Both contain schema-v2 nested metrics.
    if data.get("results_schema_version") == 2 or data.get("schema_version") == 2:
        experiments = [_dashboard_row(row) for row in data.get("experiments", [])]
        experiments.extend(_classification_checkpoint_rows(experiments))
        data["experiments"] = experiments
        data["total_experiments"] = len(data["experiments"])
        if DATASET_REG_FILE.exists():
            with open(DATASET_REG_FILE, "r") as f:
                data["dataset_registry"] = json.load(f).get("datasets", {})
        return data

    # The original report contains the other task results. Replace its old
    # segmentation rows only when the five real checkpoint evaluations exist.
    trained_segmentation = _latest_segmentation_experiments()
    if trained_segmentation:
        data["experiments"] = [
            row for row in data.get("experiments", []) if row.get("task") != "segmentation"
        ] + trained_segmentation
        data["total_experiments"] = len(data["experiments"])

    # Attach dataset metadata if available
    if DATASET_REG_FILE.exists():
        with open(DATASET_REG_FILE, "r") as f:
            reg = json.load(f)
            data["dataset_registry"] = reg.get("datasets", {})

    return data


@router.get("/curriculum-benchmark")
def get_curriculum_benchmark():
    """Return curriculum dataset counts and recorded held-out segmentation results."""
    experiment_data = get_model_experiments()
    segmentation_rows = [
        row for row in experiment_data.get("experiments", [])
        if row.get("task") == "segmentation"
        and row.get("metric_scope") == "held_out_test"
        and isinstance(row.get("mIoU"), (int, float))
        and isinstance(row.get("dice_coefficient"), (int, float))
    ]
    models = [
        {
            "architecture": row.get("architecture") or row.get("model_name"),
            "model_name": row.get("model_name"),
            "mIoU": row["mIoU"],
            "dice_coefficient": row["dice_coefficient"],
            "test_images": row.get("test_images"),
        }
        for row in segmentation_rows
    ]
    models.sort(key=lambda model: model["mIoU"], reverse=True)

    dataset = experiment_data.get("dataset_registry", {}).get("curriculum_segmentation", {})
    level_counts = dataset.get("levels", {})
    conditions = {
        "easy": "High-contrast dry concrete with distinct fracture lines",
        "medium": "Moderate surface weathering and biological dusting",
        "hard": "Damp/wet concrete, reticular cracks, complex aggregate texture",
    }
    levels = [
        {
            "level": level.title(),
            "sample_count": count,
            "surface_condition": conditions.get(level.lower(), ""),
        }
        for level, count in level_counts.items()
    ]
    sample_count = sum(level_counts.values())

    split = segmentation_rows[0] if segmentation_rows else {}
    evaluation = {
        "train_images": split.get("train_images"),
        "validation_images": split.get("validation_images"),
        "test_images": split.get("test_images"),
        "metric_scope": "held_out_test",
    }

    key_finding = None
    if models:
        display_names = {
            "unet": "U-Net",
            "unetpp": "UNet++",
            "attention_unet": "Attention U-Net",
            "hybrid_cracktrnet": "Hybrid CrackTrNet",
            "cracktrnet": "CrackTrNet",
            "combined_cracktrnet": "Combined CrackTrNet Pipeline",
        }
        best = models[0]
        best_name = display_names.get(best["architecture"], best["model_name"])
        key_finding = (
            f"{best_name} achieved the highest held-out test defect mIoU "
            f"({best['mIoU']:.2f}%) and mean Dice ({best['dice_coefficient']:.2f}%)."
        )
        baseline = next(
            (model for model in models if model["architecture"] == "unet"),
            None,
        )
        if baseline and best["architecture"] != "unet":
            key_finding += (
                f" It outperformed U-Net by {best['mIoU'] - baseline['mIoU']:.2f} "
                f"percentage points in defect mIoU and "
                f"{best['dice_coefficient'] - baseline['dice_coefficient']:.2f} "
                f"percentage points in mean Dice."
            )

    return {
        "dataset": f"{dataset.get('name', 'DamSegment Curriculum')} ({sample_count:,} patches)",
        "sample_count": sample_count,
        "levels": levels,
        "evaluation": evaluation,
        "models": models,
        "key_finding": key_finding,
    }


@router.get("/classification-history/{model_id}")
def get_classification_history(model_id: str):
    """
    Returns the epoch-by-epoch training and validation history for a defect classifier.
    """
    clean_id = model_id.lower().replace("-", "_")
    hist_name = "mobilenet" if "mobilenet" in clean_id else "resnet18"
    filename = f"history_classification_{hist_name}.json"
    file_path = HISTORY_DIR / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Classification history not found for {model_id}")
    with open(file_path, "r") as f:
        return json.load(f)


@router.get("/classification-histories")
def get_all_classification_histories():
    """
    Returns all available classification training histories keyed by model identifier.
    """
    result = {}
    for key, filename in [
        ("mobilenet_v3", "history_classification_mobilenet.json"),
        ("resnet18", "history_classification_resnet18.json")
    ]:
        file_path = HISTORY_DIR / filename
        if file_path.is_file():
            with open(file_path, "r") as f:
                result[key] = json.load(f)
    return result


@router.get("/detection-benchmark")
def get_detection_benchmark():
    """Return held-out detection metrics, validation history, and saved plot inventory."""
    return _build_detection_benchmark()


@router.get("/detection-benchmark/visualizations/{model_id}/{visualization_id}")
def get_detection_visualization(model_id: str, visualization_id: str):
    if visualization_id not in DETECTION_VISUALIZATIONS:
        raise HTTPException(status_code=404, detail="Unknown detection visualization.")
    benchmark = _build_detection_benchmark(load_parameters=False)
    models = benchmark["models"]
    model_index = next(
        (index for index, model in enumerate(models) if model["id"] == model_id),
        None,
    )
    if model_index is None:
        raise HTTPException(status_code=404, detail="Detection model was not found.")
    visualization = models[model_index]["visualizations"][visualization_id]
    if not visualization["available"]:
        raise HTTPException(
            status_code=404,
            detail=visualization["message"],
        )

    records, _ = _detection_experiment_records()
    plot = _find_detection_plot(records[model_index], visualization_id)
    if plot is None:
        raise HTTPException(status_code=404, detail="Detection visualization is unavailable.")
    return FileResponse(str(plot), media_type="image/png")
