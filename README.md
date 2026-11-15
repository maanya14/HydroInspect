# HydroInspect: AI-Powered Infrastructure Inspection & Decision-Support Platform for Hydropower Assets

**Academic Alignment:** Major Project (Semester 7: 4 Credits | Semester 8: 8 Credits)  
**Full Title:** An Integrated AI Platform for Concrete Dam Visible Distress Detection, Longitudinal Progression Tracking, Regulatory RAG Guidance, and Agentic Decision Support  
**Domain Standards:** Central Water Commission (CWC) Guidelines for Safety Inspection of Dams (June 2017) & DRIP Structural Safety Manual  

---

## 1. System Architecture Overview

```mermaid
graph TD
    subgraph Client [Frontend UI: React 19 + TypeScript + Tailwind CSS]
        UI1[Overview Dashboard]
        UI2[Asset & Component Management]
        UI3[AI Vision Inspection & Studio]
        UI4[Longitudinal SIFT Comparison]
        UI5[RAG Technical Assistant]
        UI6[Agentic Inspection Copilot]
        UI7[Audit-Ready PDF Reports]
        UI8[Research & Model Benchmarks]
    end

    subgraph Server [Backend: FastAPI + Python 3.10]
        API[REST API Gateway]
        Auth[JWT & RBAC Security]
        CV[Multi-Stage CV Engine<br/>PyTorch / MobileNet / ResNet / HybridCrackTrNet]
        Geom[Morphological Defect Quantifier]
        Reg[SIFT/ORB Registration Engine]
        RAG[Hybrid BM25 + Vector Semantic RAG]
        Agent[ReAct Copilot: 8 Deterministic Tools]
        PDF[ReportLab 4.5.1 PDF Compiler]
    end

    subgraph Storage [Persistence & Ingestion Layer]
        DB[(Relational DB: SQLite / PostgreSQL)]
        KB[(CWC / DRIP Guidelines JSON & Chunks)]
        DS[(Stratified Datasets & Pretrained Checkpoints)]
        FS[Uploads & Generated PDF Store]
    end

    Client <-->|REST APIs / Static Assets| API
    API --> Auth
    API --> CV
    API --> Geom
    API --> Reg
    API --> RAG
    API --> Agent
    API --> PDF
    CV --> DB
    Geom --> DB
    Reg --> DB
    RAG --> KB
    Agent --> DB
    PDF --> FS
```

---

## 2. The 4 Core Architectural Pillars

### Pillar 1: Independent Computer Vision Stages & Geometric Quantification
- **Binary Classification:** MobileNetV3 and ResNet18 independently predict **CRACK** or **NO_CRACK**, using each checkpoint's saved crack threshold.
- **Generic Defect Localization:** The existing two-channel FPN checkpoint is retained; inference combines its class scores into one **DEFECT** score per location and returns class-agnostic boxes and confidence. Detection output does not label boxes as cracks or spalling.
- **Pixel-Level Segmentation:**
  - Independent three-class masks: background, crack, and spalling
  - Standard U-Net baseline
  - Attention U-Net (with spatial attention gates)
  - **HybridCrackTrNet (Novel Architecture):** Convolutional encoder preserving local edge boundaries + Multi-Head Self-Attention (MHSA) bottleneck capturing long-range crack trajectories across monolith blocks.
- **Morphometrics & Calibration:** Full-image measurements derive from the union of predicted crack and spalling pixels, independently of detector boxes. Morphological thinning estimates pixel length, distance transform estimates maximum width, and optional calibration converts to metric units ($\text{mm}$, $\text{cm}^2$).

### Pillar 2: Longitudinal Comparison & Spatial Registration Engine
- **Keypoint Alignment:** SIFT/ORB keypoint extraction with FLANN / BFMatcher and Lowe's ratio test ($0.75$).
- **Geometric Warping:** RANSAC homography estimation ($H \in \mathbb{R}^{3 \times 3}$) warping previous inspection frame $t_0$ to current frame $t_1$.
- **Structural Differencing:** Pixel subtraction and mask differencing ($\Delta M = M_{t_1} \setminus M_{\text{warped } t_0}$) isolating newly developed crack extensions or aperture widening.
- **Uncertainty Gating:** If RANSAC inliers $< 15$ or $|\det(H)|$ deviates significantly, the engine triggers an **Uncertainty Alert Warning** rather than asserting false progression.

### Pillar 3: Domain-Grounded Retrieval-Augmented Generation (RAG)
- Ingests authoritative civil engineering manuals:
  - CWC Guidelines for Safety Inspection of Dams (June 2017)
  - CWC Guidelines for Preparing O&M Manuals for Dams
  - CWC Guidelines for Instrumentation of Large Dams
  - DRIP Structural Safety Manual
- **Hybrid Search:** Combines BM25 lexical keyword scoring with dense vector semantic cosine similarity.
- **Preserved Citations:** Every retrieved answer provides Document Title, Issuing Authority, Section ID, Section Name, and Page Number.
- **Abstention Policy:** Strictly refuses to fabricate when authoritative evidence is missing.

### Pillar 4: Agentic Inspection Copilot
- Coordinates 8 explicit, deterministic tools:
  1. `detect_defects(image_id_or_path)`
  2. `segment_defect(image_id_or_path, defect_id)`
  3. `measure_defect(mask_id_or_defect_id, scale_mm_per_pixel)`
  4. `get_inspection_history(asset_id, component_id)`
  5. `compare_inspections(ref_inspection_id, target_inspection_id)`
  6. `search_guidelines(query, defect_type, component_type)`
  7. `get_component_details(component_id)`
  8. `generate_report(inspection_id)`
- Maintains a full JSON audit trail of every tool call, timestamp, inputs, and outputs.
- Synthesizes findings into: Visual Observations, Historical Facts, Regulatory Guidance, and Suggested Actions.

> [!IMPORTANT]
> **Statutory Dam Safety Disclaimer:** HydroInspect is an AI-assisted inspection and decision-support system. It does **not** certify structural dam safety or predict structural collapse. All AI outputs require verification by a certified Dam Safety Officer.

---

## 3. Literature Review & Research Gaps Addressed

| Gap | Literature Limitation | HydroInspect Solution |
|---|---|---|
| **Gap 1: Isolated Vision Tasks** | Prior papers isolate classification, detection, or segmentation. | Three independent stages on the same image: binary crack/no-crack classification, selectable YOLOv8s or trained YOLO-DEW crack/spalling bounding-box detection, and three-class pixel segmentation; morphometrics derive from the full segmentation mask. |
| **Gap 2: Lack of History** | Inspections evaluated as disconnected, single-image events. | Persistent relational database linking dam assets, components, inspection cycles, images, and verified annotations. |
| **Gap 3: Fragile Longitudinal Comparison** | Scale/lighting changes misinterpreted as crack growth. | SIFT/ORB homography alignment, difference maps, area percentage tracking, and uncertainty rejection gates. |
| **Gap 4: Absence of Quantification** | Raw confidence scores without physical dimensions. | Medial axis skeleton length, maximum aperture width via distance transform, and metric scale calibration. |
| **Gap 5: Ungrounded LLMs** | Generic chatbots hallucinate dam safety guidance. | Hybrid BM25/Vector RAG over official CWC/DRIP guidelines with exact section and page citations. |
| **Gap 6: Disconnected Workflows** | Disjointed tools requiring manual human coordination. | Agentic Copilot orchestrating 8 deterministic tools with a transparent execution audit trail. |
| **Gap 7: Generalization & Leakage** | Random splits of near-duplicate scene crops. | Strict non-leaking splits and curriculum-based evaluation (Easy, Medium, Hard). |

---

## 4. Empirical Datasets

The platform was built and evaluated using empirical dam infrastructure datasets:
1. **Damage Classification Dataset:** 2,000 images ($512 \times 512$), perfectly balanced 1:1 (1,000 Crack, 1,000 Non-Crack).
2. **DamSegment Curriculum Segmentation:** 1,503 images ($640 \times 640$) across Easy (500), Medium (500), and Hard (500) subsets.
3. **Damage Detection Dataset:** 4,000 images ($640 \times 640$) with dual Pascal VOC XML and YOLO annotations (Class 0: Crack, Class 1: Spalling).
4. **DamSense Refined Segmentation:** 4,000 images ($640 \times 640$) sharing identical scene hashes with the Detection dataset.

---

## 5. Quickstart & Deployment

### Prerequisites
- Python 3.10+
- Node.js v18+ / v20+ / v24+

### Setup & Run Full Stack Application

1. **Clone or Navigate to the Workspace:**
   ```powershell
   cd "C:\Users\maany\Documents\HydroInspect MAJOR"
   ```

2. **Verify Backend & Run Self-Test Suite:**
   ```powershell
   python scripts/test_backend.py
   ```

3. **Start the FastAPI Unified Server:**
   ```powershell
   uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

   If `uvicorn` is not on your PATH, run `py -m pip install fastapi "uvicorn[standard]" torch torchvision pillow opencv-python python-multipart` first, then use `py -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload`.

4. **Access the Web Platform:**
   - Open your browser to: **`http://localhost:8000`** (serves the React 19 UI)
   - Interactive Swagger API Documentation: **`http://localhost:8000/docs`**

5. **Default Demonstration Credentials:**
   - **Inspector:** `inspector@hydroinspect.gov.in` / `inspect123`
   - **Administrator:** `admin@hydroinspect.gov.in` / `admin123`

6. **Frontend development server (optional):**
   ```powershell
   cd frontend
   npm.cmd install
   npm.cmd run dev
   ```

### Trained Segmentation Models

The AI Defect Analysis page includes the five trained multi-class segmenters stored in `backend/ml/checkpoints/`: U-Net, Attention U-Net, Hybrid CrackTrNet, CrackTrNet, and Combined CrackTrNet Pipeline. Select an image and a model, then use **Run Segmentation** for one model or **Compare All 5** to view every real checkpoint prediction.

The API automatically uses CUDA when PyTorch detects it and otherwise runs on CPU. Inference follows the evaluation pipeline exactly: RGB conversion, 256×256 bilinear resize, `ToTensor`, and ImageNet normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`). Output masks retain the training class mapping: background = 0 / black, crack = 1 / red, spalling = 2 / blue.

| Endpoint | Method | Description |
|---|---|---|
| `/api/segmentation/models` | GET | Lists checkpoints, cached load status, runtime device, and class mapping. |
| `/api/segmentation/predict` | POST | Multipart `file` and `model_id`; returns mask, overlay, defect percentages, and inference time. |
| `/api/segmentation/compare` | POST | Multipart `file`; runs all five available trained models on the same image. |

To test all checkpoint loads and predictions directly, with the backend dependencies installed:

```powershell
py -c "from pathlib import Path; from backend.app.services.segmentation_inference import SegmentationInferenceService; s=SegmentationInferenceService(); image=next(Path('datasets/sample_images').glob('*')); [print(m['name'], s.predict(image, m['id'])['inference_time_ms']) for m in s.available_models() if m['available']]"
```

### Reproducible ML Training

Training creates a timestamped checkpoint and history file by default, so the active inference checkpoints are preserved. The saved dashboard report distinguishes the checkpoint-selecting validation metrics from the final held-out test metrics.   

```powershell
# Classification: all three architectures, 45 epochs by default
py backend/ml/train_and_evaluate.py --task classification --epochs 45 --batch-size 16 --amp

# One classification architecture
py backend/ml/train_and_evaluate.py --task classification --architectures efficientnet_b0 --epochs 45 --batch-size 16 --amp

# Segmentation: all six architectures, including U-Net++
py backend/ml/train_and_evaluate.py --task segmentation --epochs 45 --batch-size 8 --image-size 256 --loss focal_tversky_dice --amp

# One segmentation architecture, one-epoch smoke test
py backend/ml/train_and_evaluate.py --task segmentation --architectures unetpp --epochs 1 --batch-size 2 --image-size 128 --run-name smoke --amp

# Model shape, loss, and single backward-pass checks without datasets
py scripts/test_ml_smoke.py
```

Use `--replace-checkpoint` only when you intentionally want a newly trained model to replace the legacy checkpoint filename used by inference.

---

## 6. API Reference Summary

| Endpoint | Method | Description |
|---|---|---|
| `/api/auth/login` | POST | Authenticates inspector/admin and issues JWT bearer token |
| `/api/dashboard/stats` | GET | Calculates real-time analytics from relational database |
| `/api/assets` | GET / POST | Retrieves or registers dam assets and components |
| `/api/inspections` | GET | Chronological inspection records with filters |
| `/api/inspections/upload` | POST | Image upload + multi-stage AI inference + measurement |
| `/api/inspections/{id}/defects/{d_id}/verify` | PUT | Inspector sign-off and annotation verification |
| `/api/comparison/align` | POST | SIFT homography alignment, difference map, and progression trend |
| `/api/rag/query` | POST | Hybrid search over CWC/DRIP guidelines with page citations |
| `/api/rag/guidelines` | GET | Lists all ingested statutory manuals and sections |
| `/api/agent/query` | POST | Agentic copilot tool orchestration with audit trail |
| `/api/reports/generate/{id}` | POST | Compiles official civil engineering PDF inspection report |
| `/api/reports/download/{id}` | GET | Streams downloadable PDF report |
| `/api/models/experiments` | GET | Returns empirical training metrics and ablation benchmarks |
| `/api/detection/models` | GET | Lists available YOLOv8s and YOLO-DEW checkpoints |
| `/api/detection/predict` | POST | Runs selected YOLO detector; multipart fields are `file` and optional `model_id` |
| `/api/models/detection-benchmark` | GET | Returns held-out detection metrics, separate validation history, and available evaluation visualizations from `backend/ml/experiments.json` |
| `/api/models/detection-benchmark/visualizations/{model_id}/{visualization_id}` | GET | Streams a saved detection evaluation visualization |
