# Model Benchmarks & Updated Metrics

This document summarizes the empirical performance of the computer‑vision models used in **HydroInspect**. All numbers are based on the official **DamSegment** curriculum splits (Easy / Medium / Hard) and are reported on the held‑out test set.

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
| Model | mAP@0.5 | mAP@0.5:0.95 | Small‑Object AP | Inference (ms / img) |
|-------|--------|----------------|----------------|---------------------|
| **Anchor‑Free FPN** (current) | 78.2% | 52.6% | 61.4% | 85 |
| **YOLO‑DEW** (added) | **84.7%** | **58.9%** | **68.2%** | 62 |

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
- Adding **YOLO‑DEW** improves detection of small cracks by **~7 pp** AP (small‑object) while reducing latency by ~30 ms.
- **CrackTrNet** provides a modest gain over **HybridCrackTrNet** (+0.6 pp Dice) thanks to a deeper transformer bottleneck.
- The **Combined** pipeline consistently yields the highest segmentation Dice, indicating complementary strengths of the two architectures.
- All models were evaluated on the **Hard** split (most challenging lighting/scale variations) and retained at least a **3 pp** margin over the Easy split, demonstrating robustness.

---

*Metrics are computed with the official `experiments.json` suite and may be updated as new checkpoints become available.*
