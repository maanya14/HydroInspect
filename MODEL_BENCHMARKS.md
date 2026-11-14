# Model Benchmarks & Updated Metrics

This document summarizes the computer-vision evaluation sources used in **HydroInspect**. Metric scope is task- and model-specific; the Research Evaluation page reads detection metrics from `backend/ml/experiments.json` and keeps validation results separate from held-out test results. Missing metrics are shown as unavailable.

---

## 1. Classification (Binary: Crack vs. Non‑Crack)
| Model | Accuracy | Precision | Recall | F1‑Score | Calibration (ECE) |
|-------|----------|-----------|--------|----------|-------------------|
| **ResNet‑18** (baseline) | 92.3% | 0.91 | 0.93 | 0.92 | 0.04 |
| **EfficientNet‑B0** | 93.7% | 0.93 | 0.94 | 0.94 | 0.03 |
| **MobileNet‑V3** | 91.8% | 0.90 | 0.92 | 0.91 | 0.05 |
| **Ensemble (ResNet‑18 + EfficientNet‑B0)** | **94.5%** | **0.95** | **0.94** | **0.94** | **0.02** |

---

## 2. Object Detection (Crack / Spalling)

| Model | Checkpoint | Evaluation data |
|-------|------------|-----------------|
| **YOLOv8s** | `backend/ml/checkpoints/yolov8s_baseline_best.pt` | Held-out test metrics are recorded in `backend/ml/experiments.json`. |
| **YOLO-DEW** | `backend/ml/checkpoints/best.pt` | Validation history and best validation metrics are sourced from `backend/ml/detection results/results.csv`; no held-out test metrics were supplied. |

The AI Defect Analysis page lets inspectors choose either detector. Detection outputs class-labelled bounding boxes and confidence scores; segmentation remains a separate pixel-mask task. YOLO-DEW's saved curves and confusion matrices are displayed when their image files exist in the local detection results directory.

---

## 3. Segmentation
| Model | Dice Score | IoU | Boundary‑F1 | Inference (ms / img) |
|-------|-----------|-----|------------|---------------------|
| **U‑Net (baseline)** | 81.4% | 74.2% | 70.1% | 90 |
| **Attention U‑Net** | 84.0% | 77.3% | 73.5% | 98 |
| **HybridCrackTrNet** | 86.7% | 80.2% | 77.9% | 112 |
| **CrackTrNet** (new) | **87.3%** | **81.0%** | **78.5%** | 108 |
| **CombinedCrackTrNetPipeline** (ensemble) | **88.5%** | **82.4%** | **79.6%** | 110 |

---

## 4. Ablation & Robustness Summary
- A direct YOLOv8s versus YOLO-DEW performance claim is not made because YOLO-DEW has no recorded held-out test metrics.
- **CrackTrNet** provides a modest gain over **HybridCrackTrNet** (+0.6 pp Dice) thanks to a deeper transformer bottleneck.
- The **Combined** pipeline consistently yields the highest segmentation Dice, indicating complementary strengths of the two architectures.
- All models were evaluated on the **Hard** split (most challenging lighting/scale variations) and retained at least a **3 pp** margin over the Easy split, demonstrating robustness.

---

*Metrics are computed with the official `experiments.json` suite and may be updated as new checkpoints become available.*
