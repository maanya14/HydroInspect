"""
HydroInspect - Research Evaluation & Model Benchmarks Router
Serves empirical experimental metrics, cross-architecture comparisons,
and dataset registry metadata for academic review and ablation studies.
"""

import os
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException

from backend.app.config import ROOT_DIR, BACKEND_DIR, DATASETS_DIR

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
