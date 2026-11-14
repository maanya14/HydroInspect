"""
HydroInspect: YOLOv8s baseline vs YOLO-DEW training and evaluation.

YOLO-DEW components are taken from the supplied notebook:
- C2f_DSC: C2f with depthwise-separable bottlenecks
- EMA: Efficient Multi-Scale Attention block
- WIoUv3BboxLoss: replaces the Ultralytics box-regression loss while
  retaining Ultralytics Distribution Focal Loss (DFL)

Expected detection dataset YAML:
  path: /absolute/or/relative/path/to/Dataset
  train: images/train
  val: images/val
  test: images/test
  names:
    0: crack
    1: spalling

Run from the HydroInspect project root:
  pip install ultralytics pyyaml
  python backend/ml/train_detection.py --data datasets/detection/data.yaml

For a quick smoke test, use --epochs 2 --batch 2.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from ultralytics import YOLO
from ultralytics.nn import tasks
from ultralytics.nn.modules import C2f
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.tal import bbox2dist


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
ML_DIR = ROOT / "backend" / "ml"
CHECKPOINT_DIR = ML_DIR / "checkpoints"
RUNS_DIR = ML_DIR / "detection_runs"
EXPERIMENTS_FILE = ML_DIR / "experiments.json"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["crack", "spalling"]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# YOLO-DEW: Depthwise-separable convolution + EMA attention
# ---------------------------------------------------------------------
class DSConv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c1, c1, k, padding=k // 2, groups=c1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.block(x)


class EMA(nn.Module):
    """Efficient Multi-Scale Attention as implemented in the supplied notebook."""
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        self.groups = math.gcd(channels, groups)
        gc = channels // self.groups
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(gc, gc, 1)
        self.conv3 = nn.Conv2d(gc, gc, 3, padding=1)
        self.gn = nn.GroupNorm(1, gc)

    def forward(self, x):
        batch, channels, height, width = x.shape
        groups = self.groups
        z = x.reshape(batch * groups, channels // groups, height, width)

        xh = self.pool_h(z)
        xw = self.pool_w(z).transpose(2, 3)
        hw = self.conv1(torch.cat([xh, xw], dim=2))
        ah, aw = torch.split(hw, [height, width], dim=2)

        attended = z * ah.sigmoid() * aw.transpose(2, 3).sigmoid()
        branch1 = self.gn(attended)
        branch2 = self.conv3(z)

        weights = torch.softmax(
            F.adaptive_avg_pool2d(branch1, 1).flatten(1), dim=1
        ).unsqueeze(1)
        features = branch2.flatten(2)
        spatial_gate = (weights @ features).reshape(
            batch * groups, 1, height, width
        )
        return (z * spatial_gate.sigmoid()).reshape(x.shape)


class DSBottleneck(nn.Module):
    def __init__(self, channels: int, shortcut: bool = True):
        super().__init__()
        self.cv1 = DSConv(channels, channels, 3)
        self.cv2 = DSConv(channels, channels, 3)
        self.add = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C2f_DSC(C2f):
    """C2f replacement used in the notebook's YOLO-DEW design."""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(DSBottleneck(self.c, shortcut) for _ in range(n))
        self.ema = EMA(c2)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.ema(self.cv2(torch.cat(y, 1)))


def register_custom_yaml_module() -> None:
    """Register C2f_DSC with the Ultralytics YAML parser."""
    tasks.C2f_DSC = C2f_DSC
    source = inspect.getsource(tasks.parse_model)
    if "C2f_DSC" not in source:
        patched = source.replace("            C2f,\\n", "            C2f,\\n            C2f_DSC,\\n")
        if patched == source:
            raise RuntimeError(
                "Could not patch this Ultralytics parse_model version. "
                "Use a compatible Ultralytics version or update the parser registration."
            )
        exec(
            compile(patched, inspect.getfile(tasks.parse_model), "exec"),
            tasks.__dict__,
        )


# ---------------------------------------------------------------------
# YOLO-DEW: WIoU v3 bounding-box loss + original DFL
# ---------------------------------------------------------------------
class WIoUv3BboxLoss(BboxLoss):
    def __init__(
        self, reg_max=16, alpha=1.7, delta=2.7, momentum=0.01, eps=1e-7
    ):
        super().__init__(reg_max)
        self.alpha = alpha
        self.delta = delta
        self.momentum = momentum
        self.eps = eps
        self.register_buffer("iou_mean", torch.tensor(1.0))

    def forward(
        self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
        target_scores, target_scores_sum, fg_mask, imgsz, stride
    ):
        fg_mask = fg_mask.bool()
        if not fg_mask.any():
            return super().forward(
                pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride
            )

        pred = pred_bboxes[fg_mask].float()
        target = target_bboxes[fg_mask].float()
        weight = target_scores.sum(-1)[fg_mask].float().unsqueeze(-1)

        inter_min = torch.maximum(pred[:, :2], target[:, :2])
        inter_max = torch.minimum(pred[:, 2:], target[:, 2:])
        inter_wh = (inter_max - inter_min).clamp(min=0)
        intersection = inter_wh[:, 0] * inter_wh[:, 1]

        pred_wh = (pred[:, 2:] - pred[:, :2]).clamp(min=0)
        target_wh = (target[:, 2:] - target[:, :2]).clamp(min=0)
        pred_area = pred_wh[:, 0] * pred_wh[:, 1]
        target_area = target_wh[:, 0] * target_wh[:, 1]
        union = pred_area + target_area - intersection
        iou = (intersection / (union + self.eps)).clamp(0.0, 1.0)
        iou_loss = (1.0 - iou).unsqueeze(-1)

        pred_center = (pred[:, :2] + pred[:, 2:]) / 2
        target_center = (target[:, :2] + target[:, 2:]) / 2
        center_distance = (pred_center - target_center).pow(2).sum(dim=-1)

        enclosing_min = torch.minimum(pred[:, :2], target[:, :2])
        enclosing_max = torch.maximum(pred[:, 2:], target[:, 2:])
        enclosing_wh = (enclosing_max - enclosing_min).clamp(min=self.eps)
        enclosing_diagonal = enclosing_wh.pow(2).sum(dim=-1).clamp(min=self.eps)
        distance_attention = torch.exp(
            center_distance / enclosing_diagonal
        ).unsqueeze(-1)

        with torch.no_grad():
            current_mean = iou_loss.detach().mean()
            self.iou_mean.mul_(1.0 - self.momentum).add_(
                current_mean * self.momentum
            )
            beta = iou_loss.detach() / (self.iou_mean.detach() + self.eps)
            alpha_tensor = torch.tensor(
                self.alpha, device=beta.device, dtype=beta.dtype
            )
            focusing = beta / (
                self.delta * torch.pow(alpha_tensor, beta - self.delta)
                + self.eps
            )

        wiou_loss = focusing * distance_attention * iou_loss
        denominator = target_scores_sum.float().clamp(min=self.eps)
        loss_iou = (wiou_loss * weight).sum() / denominator

        # Keep the standard Ultralytics DFL term.
        if self.dfl_loss:
            target_ltrb = bbox2dist(
                anchor_points, target_bboxes, self.dfl_loss.reg_max - 1
            )
            loss_dfl = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max),
                target_ltrb[fg_mask],
            ) * weight.to(pred_dist.dtype)
            loss_dfl = loss_dfl.sum() / denominator
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_scaled = pred_dist * stride
            pred_scaled[..., 0::2] /= imgsz[1]
            pred_scaled[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(
                    pred_scaled[fg_mask], target_ltrb[fg_mask],
                    reduction="none"
                ).mean(-1, keepdim=True) * weight.to(pred_dist.dtype)
            ).sum() / denominator

        return loss_iou, loss_dfl


_ORIGINAL_INIT_CRITERION = DetectionModel.init_criterion


def init_criterion_with_wiou(self):
    criterion = _ORIGINAL_INIT_CRITERION(self)
    criterion.bbox_loss = WIoUv3BboxLoss(
        reg_max=self.model[-1].reg_max,
        alpha=1.7,
        delta=2.7,
        momentum=0.01,
    ).to(next(self.parameters()).device)
    return criterion


def build_dew_yaml(output_path: Path) -> Path:
    """Create a YOLOv8s-shaped YAML with every C2f block replaced by C2f_DSC."""
    # Load the official model definition from the installed Ultralytics package.
    base = YOLO("yolov8s.yaml")
    cfg = copy.deepcopy(base.model.yaml)
    cfg["nc"] = len(CLASS_NAMES)

    replaced = 0
    for section in ("backbone", "head"):
        for layer in cfg.get(section, []):
            if len(layer) >= 4 and layer[2] == "C2f":
                layer[2] = "C2f_DSC"
                replaced += 1
    if replaced == 0:
        raise RuntimeError(
            "No C2f layers found in yolov8s.yaml. Check the installed Ultralytics model config."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return output_path


def load_existing_experiments():
    if not EXPERIMENTS_FILE.exists():
        return []
    try:
        payload = json.loads(EXPERIMENTS_FILE.read_text(encoding="utf-8"))
        return payload.get("experiments", []) if isinstance(payload, dict) else []
    except (OSError, json.JSONDecodeError):
        backup = EXPERIMENTS_FILE.with_name(
            f"experiments_backup_{datetime.now():%Y%m%d_%H%M%S}.json"
        )
        EXPERIMENTS_FILE.replace(backup)
        print(f"WARNING: invalid experiments.json backed up to {backup}")
        return []


def extract_metrics(metrics):
    box = getattr(metrics, "box", None)
    if box is None:
        return {}
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "per_class_map50": [float(x) for x in getattr(box, "maps", [])],
    }


def train_one(
    model_name: str, data_yaml: Path, args, custom_dew: bool
) -> dict:
    run_name = f"{model_name}_{args.run_id}"
    run_dir = RUNS_DIR / run_name
    project_dir = RUNS_DIR

    if custom_dew:
        register_custom_yaml_module()
        DetectionModel.init_criterion = init_criterion_with_wiou
        yaml_path = build_dew_yaml(RUNS_DIR / "yolov8s_dew.yaml")
        model = YOLO(str(yaml_path))
        # Transfer matching pretrained YOLOv8s weights into the modified graph.
        model.load("yolov8s.pt")
        module_counts = {
            "C2f_DSC": sum(isinstance(m, C2f_DSC) for m in model.model.modules()),
            "EMA": sum(isinstance(m, EMA) for m in model.model.modules()),
            "WIoUv3": True,
        }
    else:
        DetectionModel.init_criterion = _ORIGINAL_INIT_CRITERION
        model = YOLO("yolov8s.pt")
        module_counts = {"C2f_DSC": 0, "EMA": 0, "WIoUv3": False}

    start = time.time()
    train_result = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        amp=args.amp,
        project=str(project_dir),
        name=run_name,
        exist_ok=args.exist_ok,
        plots=True,
        save=True,
        seed=args.seed,
        deterministic=True,
        verbose=True,
    )
    elapsed = time.time() - start

    best_path = Path(model.trainer.best)
    if not best_path.exists():
        raise FileNotFoundError(f"Training completed but best checkpoint not found: {best_path}")

    # Explicit held-out test evaluation, separate from validation metrics.
    best_model = YOLO(str(best_path))
    test_result = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
        project=str(run_dir / "evaluation"),
        name="test",
        exist_ok=True,
    )

    # Training's final validation metrics are retained separately.
    val_metrics = extract_metrics(getattr(train_result, "results_dict", {}) if False else model.trainer.metrics)
    test_metrics = extract_metrics(test_result)

    return {
        "model_name": "YOLO-DEW" if custom_dew else "YOLOv8s",
        "task": "detection",
        "architecture": "yolov8s_dew" if custom_dew else "yolov8s",
        "dataset": str(data_yaml),
        "epochs_requested": args.epochs,
        "training_time_s": round(elapsed, 2),
        "image_size": args.imgsz,
        "batch_size": args.batch,
        "seed": args.seed,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "precision": test_metrics.get("precision"),
        "recall": test_metrics.get("recall"),
        "mAP50": test_metrics.get("mAP50"),
        "mAP50_95": test_metrics.get("mAP50_95"),
        "checkpoint_file": str(best_path.relative_to(ROOT)) if best_path.is_relative_to(ROOT) else str(best_path),
        "run_directory": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "components": module_counts,
        "status": "completed",
    }


def validate_dataset_yaml(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("train", "val", "test", "names"):
        if key not in cfg:
            raise ValueError(
                f"Dataset YAML must define '{key}'. The test split is required for held-out evaluation."
            )
    names = cfg["names"]
    if isinstance(names, dict):
        values = [names[k] for k in sorted(names, key=lambda x: int(x))]
    else:
        values = list(names)
    if len(values) != 2:
        raise ValueError(f"Expected exactly 2 detection classes (crack, spalling); found {values}")
    if [str(v).lower() for v in values] != CLASS_NAMES:
        raise ValueError(
            f"Expected class order {CLASS_NAMES}; dataset YAML currently has {values}. "
            "Update class mapping only if your annotation IDs use a different order."
        )


def parse_args():
    p = argparse.ArgumentParser(description="Train and compare HydroInspect YOLO detectors.")
    p.add_argument("--data", required=True, help="Path to detection dataset data.yaml")
    p.add_argument("--model", choices=["both", "yolov8s", "yolo-dew"], default="both")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--exist-ok", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    data_yaml = Path(args.data).expanduser().resolve()
    validate_dataset_yaml(data_yaml)

    models_to_run = []
    if args.model in ("both", "yolov8s"):
        models_to_run.append(("yolov8s", False))
    if args.model in ("both", "yolo-dew"):
        models_to_run.append(("yolo_dew", True))

    new_results = []
    for name, is_dew in models_to_run:
        print(f"\\n{'=' * 70}\\nTraining {name}\\n{'=' * 70}")
        # Restore original criterion before each model, then patch only YOLO-DEW.
        DetectionModel.init_criterion = _ORIGINAL_INIT_CRITERION
        result = train_one(name, data_yaml, args, is_dew)
        new_results.append(result)

    # Preserve classification and segmentation experiments; replace only
    # previous detection rows for these same architectures.
    previous = load_existing_experiments()
    updated_architectures = {row["architecture"] for row in new_results}
    preserved = [
        row for row in previous
        if not (
            row.get("task") == "detection"
            and row.get("architecture") in updated_architectures
        )
    ]
    all_results = preserved + new_results

    payload = {
        "results_schema_version": 2,
        "updated_at": datetime.now().isoformat(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "experiments": all_results,
        "notes": [
            "Detection test metrics are computed on the explicit held-out test split.",
            "YOLOv8s is the standard Ultralytics baseline.",
            "YOLO-DEW uses C2f_DSC depthwise-separable bottlenecks, EMA attention, and the notebook's WIoUv3 bbox-loss adaptation while retaining DFL.",
            "Compare models using the same dataset split, image size, seed, and training budget.",
            "YOLO-DEW is an experimental modification; it should not be described as superior unless held-out test metrics support that conclusion.",
        ],
    }
    EXPERIMENTS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = {
        "run_id": args.run_id,
        "data_yaml": str(data_yaml),
        "results": new_results,
    }
    summary_path = RUNS_DIR / f"detection_comparison_{args.run_id}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\\nUpdated master experiments file: {EXPERIMENTS_FILE}")
    print(f"Run summary: {summary_path}")
    for row in new_results:
        print(
            f"{row['model_name']}: "
            f"P={row.get('precision')} R={row.get('recall')} "
            f"mAP50={row.get('mAP50')} mAP50-95={row.get('mAP50_95')}"
        )


if __name__ == "__main__":
    main()
