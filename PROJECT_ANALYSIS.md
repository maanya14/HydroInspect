# HydroInspect: Comprehensive Project Analysis & Architectural Specification

**Project Title:** HydroInspect — An AI-Powered Infrastructure Inspection and Decision-Support Platform for Hydropower Assets  
**Academic Alignment:** Major Project (Semester 7: 4 Credits | Semester 8: 8 Credits)  
**Authors & Roles:** Senior AI/ML Engineer, Computer Vision Researcher, AI Architect, Full-Stack Developer, and Research Project Mentor  
**Date:** November 2026  
**Status:** Architecture Finalized & Verified Against Empirical Workspace Datasets  

---

## 1. Executive Summary & Project Objectives

Concrete dams and hydropower civil assets undergo continuous physical distress from hydrostatic loading, thermal cycling, freeze-thaw cycles, alkali-aggregate reactions, and hydraulic abrasion. Visual inspection remains the primary line of defense for civil structural maintenance. However, standard inspection methodologies suffer from severe systemic limitations:
1. **Isolated Vision Models:** Computer vision literature predominantly develops isolated algorithms (crack classification *or* bounding-box detection *or* pixel segmentation) that do not communicate or provide holistic engineering insights.
2. **Amnesic Inspections:** Inspections are evaluated as discrete, one-off events; defects discovered in image $t_k$ are not automatically tracked or registered against baseline imagery from $t_0$.
3. **Absence of Geometric Quantification:** Raw confidence scores (e.g., "Crack: 0.94") provide zero insight into crack length, aperture (width), or spalling area.
4. **Ungrounded & Risky GenAI:** Deploying generic LLM chatbots to infrastructure queries results in hallucinations and dangerous advice ungrounded in authoritative civil guidelines.
5. **Human-Machine Disconnect:** Inspectors lack an integrated tool that ties visual detection, historical evolution, regulatory standards (CWC / DRIP), and automated audit-ready PDF reporting together.

**HydroInspect** addresses these challenges by developing an integrated, research-oriented, production-grade infrastructure inspection and decision-support web platform. The platform is built upon four foundational pillars:
- **Pillar 1: Multi-Stage Computer Vision & Geometry Pipeline:** Defect classification, bounding-box localization, semantic/instance segmentation, and physical/pixel defect quantification.
- **Pillar 2: Longitudinal Inspection Intelligence & Registration Engine:** Persistent asset-component tracking, robust feature-matching (ORB/SIFT/Homography) for repeat inspections, visual change indicator maps, and confidence-gated alignment warnings.
- **Pillar 3: Domain-Grounded Retrieval-Augmented Generation (RAG):** Persistent sparse TF-IDF, BM25, and IDF-weighted lexical retrieval over the CWC/DRIP JSON knowledge base, with original-page citations, measured E1-E4 comparisons, and strict abstention rules.
- **Pillar 4: Agentic Inspection Copilot:** Deterministic tool orchestration (`detect_defects`, `segment_defect`, `measure_defect`, `get_inspection_history`, `compare_inspections`, `search_guidelines`, `get_component_details`, `generate_report`) executing transparent, audited workflows.

> [!IMPORTANT]
> **Safety Boundary & Disclaimer:** HydroInspect is an AI-assisted inspection and decision-support tool. It **never** claims to certify structural dam safety or predict structural collapse. All AI outputs are categorized as visual observations, historical facts, or technical suggestions requiring human engineering validation.

---

## 2. Literature Review Analysis

A critical evaluation of 11 benchmark research studies informs the technical direction of HydroInspect:

| # | Research Paper | Primary Findings & Metrics | Key Takeaways | Identified Limitations & Research Gaps | How HydroInspect Improves Upon It |
|---|---|---|---|---|---|
| 1 | **CNN-Transformer Hybrid Network for Concrete Dam Crack Patrol Inspection (2024)** | Proposed *CrackTrNet*, combining CNN local features and Transformer global context; achieved 97.60% accuracy, 89.10% MIoU, 34.86 MB model. | Hybrid architectures balance local boundary detail (crack edges) with global receptive fields; lightweight models are critical for patrol inspection. | Limited to crack segmentation in isolation; no lifecycle asset management, historical comparison, or regulatory compliance. | Integrates hybrid CNN-Transformer segmentation into an end-to-end inspection record with component linkage, historical diffs, and RAG guidance. |
| 2 | **Deep Learning-Based Method for Detection and Feature Quantification of Microscopic Cracks on Concrete Dams (2025)** | Evaluated *YOLO-DEW* detector + U-Net segmentation; achieved 83.5% mAP, 80.73% mIoU, 86.49% mPA. | Detection accurately localizes candidate regions; segmentation extracts precise pixel boundaries; feature quantification requires reference scale. | Reticular (networked) crack localization remains noisy; physical metric conversion is fragile without explicit calibration metadata. | Implements dual-stage pipeline (YOLO detection + U-Net/Transformer segmentation), extracts pixel skeletons/contours, stores calibration metadata, and marks uncalibrated metrics explicitly. |
| 3 | **DamCrack: Drone & Smartphone Dataset for 2D/3D Damage Assessment in Concrete Dams (2026)** | Introduced high-resolution drone/smartphone dam imagery covering cracks, spalling, and seepage under varied illumination. | Field dam imagery has distinct texture, moisture, aggregate, and illumination compared to bridge/pavement concrete. | Static dataset; lacks persistent database schemas, longitudinal tracking mechanisms, or automated reporting systems. | Uses dam-specific domain imagery as core benchmark; links observations across temporal inspections with spatial registration. |
| 4 | **Review on CV-Based Crack Detection & Quantification Methodologies for Civil Structures (2022)** | Surveyed image processing and deep learning paradigms from thresholding to deep semantic networks. | No single task (classification, detection, or segmentation) fulfills engineering requirements alone; quantification requires calibration. | Existing literature is fragmented into single-task benchmarks with minimal cross-task synthesis. | Unifies classification, detection, segmentation, and quantification into a synchronized, single-pane inspection interface. |
| 5 | **DamSegment: Curriculum-Structured Image Dataset for Damage Assessment of Concrete Dams (2026)** | 3,500 dam surface patches organized by difficulty (Easy, Medium, Hard) capturing severe lighting, wet concrete, and complex crack patterns. | Curriculum learning allows neural networks to master evident defects before learning ambiguous micro-cracks and weathered surfaces. | Does not explore cross-dataset transferability or operational deployment within civil engineering inspection workflows. | Directly ingests the curriculum hierarchy (Easy/Medium/Hard) to benchmark baseline U-Net vs. Attention U-Net vs. CNN-Transformer architectures. |
| 6 | **A Review of Crack Research in Concrete Structures Based on Data-Driven Algorithms (2025)** | Analyzed state-of-the-art in crack identification, depth estimation, and structural reliability. | Data-driven crack analysis must acknowledge physics boundaries; visual surface cracking cannot directly deduce internal stress or rebar yield. | Systems frequently overclaim predictive capabilities regarding structural failure without multiphysical sensor coupling. | Enforces strict safety boundary: outputs visible observations and physical proxies without pseudo-scientific structural safety certification. |
| 7 | **Pavement Maintenance Decision-Making via RAG with LLMs (2026)** | Demonstrated that combining BM25 and dense vector retrieval improved maintenance decision accuracy by 6.2–7.4%. | Hybrid lexical + semantic retrieval is essential for technical civil terminology and maintenance codes. | Pavement maintenance codes do not transfer to dam safety guidelines; no integration with visual segmentation masks. | Adapts hybrid RAG to Indian Central Water Commission (CWC) and DRIP dam manuals, feeding visual defect metrics directly into guideline retrieval queries. |
| 8 | **Comparison of Deep CNNs and Edge Detectors for Image-Based Crack Detection (2018)** | Demonstrated that classical edge detectors (Sobel, Canny) suffer high false-positive rates on textured concrete compared to CNNs. | Classical edge detection is noisy on rough dam faces, but feature matching (ORB/SIFT) remains superior for geometric registration. | Misapplied edge detectors to classification rather than combining geometric feature matching with deep learning. | Uses deep learning for semantic defect identification and classical keypoint matching (ORB/SIFT/RANSAC) for image alignment and registration. |
| 9 | **MRAG-Based Generative AI Framework for Infrastructure Maintenance Decision Support (2026)** | Multi-head domain-specific retrieval architecture with explicit fallback/abstention when facility evidence is missing. | Maintenance assistants must refuse to answer or issue uncertainty warnings when evidence is deficient. | Generic infrastructure focus; does not link visual inspection images to specific asset components or longitudinal databases. | Implements abstention protocols and uncertainty-aware answers with explicit source document, chapter, and page citations. |
| 10 | **Guided O&M with RAG: System Design & Evaluation at a Machine Manufacturer (2026)** | Evaluated RAG context conformity, answer completeness, retrieval recall, and latency under technical documentation. | Technical assistants must be evaluated for groundedness and citation fidelity rather than mere linguistic fluency. | Evaluated only industrial machinery; dam safety engineering requires strict adherence to statutory regulatory checklists. | Establishes formal RAG evaluation metrics (Groundedness, Citation Accuracy, Unsupported Claim Rate, Retrieval Recall). |
| 11 | **SDNET2018: Annotated Image Dataset for Non-Contact Concrete Crack Detection (2018)** | 56,000+ concrete images from bridge decks, walls, and pavements. | Benchmark dataset for pretraining and baseline concrete classification. | Non-dam domain; aggregate distribution, biological growth, and weathering on dam faces differ markedly. | Uses generic concrete datasets solely for pretraining/baseline transferability, reserving dam-specific datasets for primary evaluation. |

---

## 3. Research Gaps & HydroInspect Solutions

```mermaid
flowchart TD
    subgraph Literature Gaps
        G1[Gap 1: Isolated CV Tasks]
        G2[Gap 2: Lack of Inspection History]
        G3[Gap 3: Fragile Longitudinal Comparison]
        G4[Gap 4: Absence of Geometric Measurement]
        G5[Gap 5: Ungrounded LLM Hallucinations]
        G6[Gap 6: Disconnected Inspection Workflows]
        G7[Gap 7: Poor Generalization & Data Leakage]
    end

    subgraph HydroInspect Solutions
        S1[Unified Multi-Stage Vision Pipeline<br/>Classification + Detection + Segmentation]
        S2[Persistent Relational Inspection Database<br/>Asset -> Component -> Inspection -> Defects]
        S3[Feature Alignment & Registration Engine<br/>ORB/SIFT + Homography + Mask Diff + Uncertainty Flag]
        S4[Morphological Geometric Quantification<br/>Skeletonization + Pixel Area + Calibrated Metric Conversion]
        S5[Domain RAG Knowledge Base<br/>CWC & DRIP JSON + Persisted TF-IDF/BM25 + Page Citations]
        S6[Agentic Inspection Copilot<br/>Deterministic Tools + Transparent Audit Trail]
        S7[Rigorous Dataset Stratification & Domain Adaptation<br/>Curriculum Benchmarks + No Image-Leak Splits]
    end

    G1 --> S1
    G2 --> S2
    G3 --> S3
    G4 --> S4
    G5 --> S5
    G6 --> S6
    G7 --> S7
```

### Detailed Gap-to-Solution Mapping:
- **Gap 1: Isolated Computer Vision Approaches**  
  *HydroInspect Solution:* A synchronized vision pipeline. Input inspection images are first classified (crack vs non-crack), localized via multi-defect bounding boxes (Crack, Spalling), segmented at the pixel level (binary/multiclass masks), and overlaid with morphological measurement contours.
- **Gap 2: Limited Integration of Inspection History**  
  *HydroInspect Solution:* A fully normalized relational database (PostgreSQL / SQLite with SQLAlchemy) storing assets (e.g., Bhakra Dam, Idukki Dam), components (Spillway Bay 1, Drainage Gallery Left, Upstream Face Block 4), inspection events, original images, detected defects, segmentation masks, and inspector annotations over time.
- **Gap 3: Lack of Reliable Longitudinal Defect Comparison**  
  *HydroInspect Solution:* Dual-image registration engine using ORB/SIFT feature detection, RANSAC homography estimation, geometric warping, and segmentation mask subtraction. If homography inliers or SSIM fall below safety thresholds ($\tau_{\text{inliers}} < 15$), the system emits an **Uncertain Alignment Warning** rather than asserting false crack growth.
- **Gap 4: Lack of Physical Quantification**  
  *HydroInspect Solution:* Morphological contour analysis and medial axis skeletonization extract pixel length, maximum pixel aperture (width), perimeter, and pixel area. An integrated calibration tool accepts a known physical scale (e.g., mm/pixel or physical target dimension); in the absence of calibration, measurements are displayed in pixel units with an explicit "Uncalibrated" badge.
- **Gap 5: Generic LLM Responses Not Sufficiently Grounded**  
  *HydroInspect Solution:* Authoritative RAG pipeline indexing CWC Dam Inspection Guidelines (2017), CWC Dam O&M Manuals, CWC Instrumentation Guidelines, and DRIP safety manuals. Preserves strict page-level metadata (`Document: CWC Inspection Manual 2017, Section: 4.3.2, Page: 48`). If retrieved context confidence is low, the model abstains: *"Sufficient evidence is unavailable in the ingested dam guidelines."*
- **Gap 6: Disconnected Inspection Workflows**  
  *HydroInspect Solution:* An agentic inspection copilot with 8 explicit deterministic tools. The agent coordinates vision, database, comparison, guideline retrieval, and report compilation into a verifiable audit trail.
- **Gap 7: Limited Validation Under Varying Conditions**  
  *HydroInspect Solution:* Rigorous evaluation across curriculum difficulties (Easy, Medium, Hard), cross-dataset validation, test-time augmentation (TTA) uncertainty estimation, and strict split protocols preventing identical scene crops from leaking between train and test sets.

---

## 4. Empirical Dataset Analysis

Following comprehensive file-level inspection of the archives in `DamSegement` and `DamSense`, the real empirical dataset statistics are established without fabrication:

### 4.1 Dataset Inventory

```mermaid
pie title Dataset Distribution by Task
    "Classification (2,000 images)" : 2000
    "Detection (4,000 images)" : 4000
    "DamSegment Curriculum (1,503 images)" : 1503
    "DamSense Refined Segmentation (4,000 images)" : 4000
```

| Archive Path | Uncompressed Contents | Image Count | Image Resolution | Annotation Format | Ground Truth Classes | Class Distribution |
|---|---|---|---|---|---|---|
| `DamSegement/Damage Classification.zip` | `Damage Classification/Crack/`<br/>`Damage Classification/Non-Crack/` | **2,000** | $512 \times 512 \times 3$ | Directory-based classification labels | Class 0: Crack<br/>Class 1: Non-Crack | **1,000** Crack (50%)<br/>**1,000** Non-Crack (50%)<br/>*Perfectly balanced 1:1* |
| `DamSegement/Damage Detection.zip` | `Damage Detection/images/`<br/>`Damage Detection/labels/Pascal Voc/`<br/>`Damage Detection/labels/Yolo/` | **4,000** (`A1.jpg` – `A4000.jpg`) | $640 \times 640 \times 3$ | Dual: Pascal VOC XML + YOLO TXT (`<class> <x_c> <y_c> <w> <h>`) | Class 0: Crack<br/>Class 1: Spalling / Surface Distress | Class 0: **39,056** boxes (88.7%)<br/>Class 1: **4,982** boxes (11.3%)<br/>*Imbalanced ~8:1* |
| `DamSegement/Damage Segmentaion.zip` | `Damage Segmentaion/Easy/`<br/>`Damage Segmentaion/Medium/`<br/>`Damage Segmentaion/Hard/`<br/>(Each with `Images/`, `Labels/Mask/`, `Labels/Pascal VOC/`, `Labels/Yolo/`) | **1,503** (Easy: 501, Medium: 501, Hard: 501) | $640 \times 640 \times 3$ | Tri-format: PNG binary masks ($[0, 255]$), COCO/VOC JSON polygons, YOLO segmentation TXT | Class 0: Crack<br/>Class 1: Spalling | Class 0: **19,229** polygon instances (97.5%)<br/>Class 1: **481** polygon instances (2.5%)<br/>*Severe imbalance ~40:1* |
| `DamSense/Damage Segmentaion.zip` | `Damage Segmentaion/Images/`<br/>`Damage Segmentaion/Labels/Mask/`<br/>`Damage Segmentaion/Refined Labels/Mask/`<br/>`...Pascal Voc/`, `...Yolo/` | **4,000** (`A1.jpg` – `A4000.jpg`) | $640 \times 640 \times 3$ | PNG binary masks ($[0, 255]$), VOC XML, YOLO TXT | Class 0: Crack<br/>Class 1: Spalling | **4,000** base masks + **4,000** human-refined masks |

### 4.2 Key Empirical Findings from Dataset Inspection:
1. **Detection & DamSense Segmentation Alignment:** MD5 hash verification confirmed that `Damage Detection.zip` and `DamSense/Damage Segmentaion.zip` share the exact same 4,000 concrete dam images (`A1.jpg` to `A4000.jpg`). This allows unified multi-task learning and simultaneous detection and segmentation benchmarking on identical imagery.
2. **Aspect Ratio Signatures Confirming Class Semantics:**
   - Class 0 bounding boxes exhibit a mean aspect ratio of **3.14** (median: **2.41**), confirming elongated linear cracks.
   - Class 1 bounding boxes exhibit a mean aspect ratio of **1.53** (median: **1.29**), confirming compact areal distress (spalling / surface patches).
3. **Curriculum Complexity in DamSegment:**
   - **Easy:** High-contrast cracks on clean concrete surfaces with uniform lighting.
   - **Medium:** Minor weathering, surface roughing, and moderate lighting variations.
   - **Hard:** Weathered, wet/damp concrete surfaces, complex reticular crack networks, and low-contrast illumination.
4. **Data Leakage Safeguards:**
   - The 2,000 classification images and 1,503 curriculum segmentation images have **zero hash overlap** with the 4,000 detection/DamSense images.
   - In splits, images from the same source series are kept strictly within their designated train/val/test partitions.

---

## 5. Novel & Baseline ML/DL Methodologies

### 5.1 Defect Classification
- **Baselines:** ResNet50, MobileNetV3-Large, EfficientNet-B0.
- **Novelty & Improvements:**
  - Transfer learning with ImageNet pretraining, fine-tuned on $512 \times 512$ dam surface patches.
  - Class-weighted Cross-Entropy loss and Focal Loss ($\gamma = 2.0$) to counter subtle boundary artifacts.
  - Temperature scaling confidence calibration to prevent overconfident classification under rain/dirt artifacts.

### 5.2 Defect Detection
- **Baseline:** YOLO-family (YOLOv8/v11 architecture and PyTorch anchor-free detection head).
- **Novelty & Improvements:**
  - Multi-scale feature fusion (FPN + PAN) configured for small, thin crack detection.
  - IoU-based loss (CIoU / Complete IoU) accounting for extreme aspect ratios ($\text{AR} > 3.0$).
  - Per-class evaluation reporting mAP@50 and mAP@50-95 for Cracks and Spalling separately.

### 5.3 Pixel-Level Segmentation
- **Baselines:** U-Net (ResNet34 backbone), DeepLabV3+ with Atrous Spatial Pyramid Pooling (ASPP).
- **Novel Architecture — Hybrid CNN-Transformer (CrackTrNet / SegFormer-inspired):**
  - **Encoder:** Hierarchical convolutional stages for high-resolution local crack edge extraction coupled with lightweight Multi-Head Self-Attention (MHSA) blocks capturing long-range spatial crack continuity across dam monolith joints.
  - **Loss Function:** Combined Boundary-Aware Focal-Dice Loss:
    $$\mathcal{L}_{\text{total}} = \alpha \mathcal{L}_{\text{Dice}} + \beta \mathcal{L}_{\text{Focal}} + \lambda \mathcal{L}_{\text{Boundary}}$$
    addressing the 40:1 class imbalance and penalizing fuzzy crack perimeter predictions.
  - **Curriculum Learning Validation:** Training progression: Easy $\rightarrow$ Medium $\rightarrow$ Hard.

### 5.4 Longitudinal Comparison & Uncertainty Estimation
- **Alignment:** ORB & SIFT keypoint detection with Fast Library for Approximate Nearest Neighbors (FLANN) matching and RANSAC homography estimation ($H \in \mathbb{R}^{3 \times 3}$).
- **Change Visualization:** Warped registration of $I_{\text{prev}}$ to $I_{\text{curr}}$, computing structural difference maps and segmentation mask subtraction:
  $$\Delta M = M_{\text{curr}} \setminus M_{\text{warped\_prev}}$$
- **Uncertainty & Rejection Gate:** If keypoint matches $N_{\text{matches}} < 15$ or homography determinant $|\det(H)| < 0.2$ or $|\det(H)| > 5.0$, comparison confidence is flagged as **LOW / UNRELIABLE**, and the UI displays an explicit alignment warning.

---

## 6. System Architecture & Technology Stack

```mermaid
graph TD
    subgraph Client [Frontend UI - React 19 + TypeScript + Vite + Tailwind CSS]
        UI1[Main Dashboard]
        UI2[Asset & Component Management]
        UI3[AI Vision Inspection & Annotation Studio]
        UI4[Historical Comparison Engine]
        UI5[RAG Technical Assistant Chat]
        UI6[PDF Inspection Report Generator]
        UI7[Model Registry & Research Evaluation]
    end

    subgraph Server [Backend Core - FastAPI + Python 3.10]
        API[FastAPI REST API & Router]
        Auth[JWT Auth & RBAC - Inspector / Admin]
        CV_Engine[Computer Vision Service<br/>Torch / OpenCV / YOLO / Hybrid Segmentation]
        Geom_Engine[Defect Morphometrics & Calibration Engine]
        Align_Engine[SIFT/ORB Registration & Change Tracker]
        RAG_Engine[RAG Pipeline: TF-IDF + BM25 + IDF Lexical Scoring]
        Agent_Engine[Agentic Tool Orchestrator & Audit Logger]
        Report_Engine[ReportLab PDF Generation Service]
    end

    subgraph Data [Storage & Database Layer]
        DB[(Relational DB: SQLite / PostgreSQL<br/>SQLAlchemy ORM)]
        VectorDB[(Vector Store: In-Memory / ChromaDB<br/>CWC & DRIP Chunk Embeddings)]
        FileStore[Local Storage<br/>Images, Masks, Uploads, PDFs]
    end

    Client <-->|REST APIs / Multi-part Uploads| API
    API --> Auth
    API --> CV_Engine
    API --> Geom_Engine
    API --> Align_Engine
    API --> RAG_Engine
    API --> Agent_Engine
    API --> Report_Engine
    CV_Engine --> DB
    Geom_Engine --> DB
    Align_Engine --> DB
    RAG_Engine --> VectorDB
    Agent_Engine --> DB
    Report_Engine --> FileStore
```

### Complete Technology Stack:
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Lucide React icons, Recharts for dynamic inspection analytics, Canvas API for interactive bounding-box and segmentation overlay rendering.
- **Backend:** FastAPI (async, OpenAPI documentation, Pydantic v2 data models), Uvicorn.
- **Computer Vision & Scientific Computing:** PyTorch 2.12.1, Torchvision, OpenCV 4.13, Albumentations, NumPy, SciPy, Scikit-learn.
- **Database & Storage:** SQLAlchemy 2.0 ORM, SQLite (local development) / PostgreSQL ready, Local file storage for inspection imagery, masks, and generated reports.
- **RAG & Knowledge Base:** Section-bounded paragraph/sentence chunking of the CWC/DRIP JSON knowledge base; persisted scikit-learn TF-IDF vectorizer, vocabulary, IDF weights, SciPy sparse matrix, and BM25 index; current 55:45 cosine/IDF-overlap production scoring with original-page citations and an E1-E4 benchmark.
- **Agentic AI:** Deterministic tool-orchestration engine with 8 explicit tools, execution state tracking, and auditable JSON trace logging.
- **Reporting:** ReportLab 4.5.1 for automated engineering PDF reports.

---

## 7. Database Schema Design

The normalized relational database includes the following key entities:

```mermaid
erDiagram
    USERS ||--o{ INSPECTIONS : conducts
    ASSETS ||--|{ COMPONENTS : contains
    COMPONENTS ||--o{ INSPECTIONS : inspected_at
    INSPECTIONS ||--|{ INSPECTION_IMAGES : captures
    INSPECTION_IMAGES ||--o{ DETECTED_DEFECTS : identifies
    DETECTED_DEFECTS ||--o{ SEGMENTATION_RESULTS : segments
    DETECTED_DEFECTS ||--o{ DEFECT_MEASUREMENTS : quantifies
    INSPECTIONS ||--o{ INSPECTION_COMPARISONS : target_inspection
    INSPECTIONS ||--o{ INSPECTION_COMPARISONS : reference_inspection
    GUIDELINES ||--|{ DOCUMENT_CHUNKS : chunks
    CHAT_SESSIONS ||--|{ CHAT_MESSAGES : logs
    INSPECTIONS ||--o{ GENERATED_REPORTS : documented_in
```

1. **`users`:** `id`, `email`, `hashed_password`, `full_name`, `role` (`inspector`, `admin`), `is_active`, `created_at`.
2. **`assets`:** `id`, `name` (e.g. "Bhakra Dam"), `asset_type` (Gravity, Arch, Embankment), `location`, `commissioning_year`, `height_meters`, `crest_length_meters`, `created_at`.
3. **`components`:** `id`, `asset_id` (FK), `name` (e.g. "Spillway Chute Bay 2"), `component_type` (Spillway, Gallery, Crest, Downstream Face, Still Basin), `identifier_code`, `description`, `created_at`.
4. **`inspections`:** `id`, `asset_id` (FK), `component_id` (FK), `inspector_id` (FK), `inspection_date`, `status` (`completed`, `pending_review`), `notes`, `created_at`.
5. **`inspection_images`:** `id`, `inspection_id` (FK), `file_path`, `thumbnail_path`, `resolution_w`, `resolution_h`, `is_calibrated`, `scale_mm_per_pixel`, `created_at`.
6. **`detected_defects`:** `id`, `image_id` (FK), `defect_class` (`crack`, `spalling`), `confidence`, `bbox_xmin`, `bbox_ymin`, `bbox_xmax`, `bbox_ymax`, `model_version`, `inspector_verified`, `created_at`.
7. **`segmentation_results`:** `id`, `defect_id` (FK), `mask_path`, `pixel_count`, `iou_score`, `model_type`, `created_at`.
8. **`defect_measurements`:** `id`, `defect_id` (FK), `pixel_area`, `pixel_length`, `pixel_max_width`, `pixel_perimeter`, `metric_area_cm2`, `metric_length_mm`, `metric_max_width_mm`, `is_calibrated`, `calibration_metadata`, `created_at`.
9. **`inspection_comparisons`:** `id`, `reference_inspection_id` (FK), `target_inspection_id` (FK), `component_id` (FK), `homography_inliers`, `alignment_status` (`reliable`, `uncertain`, `failed`), `ssim_score`, `area_change_percentage`, `change_mask_path`, `uncertainty_warning`, `created_at`.
10. **`guidelines` & `document_chunks`:** `id`, `title`, `issuing_authority` (CWC, DRIP, USBR), `version_year`, `chunk_id`, `chunk_text`, `page_number`, `section_number`, `created_at`.
11. **`chat_sessions` & `chat_messages`:** `id`, `user_id` (FK), `title`, `role` (`user`, `assistant`, `tool`), `content`, `citations`, `tool_calls`, `created_at`.
12. **`generated_reports`:** `id`, `inspection_id` (FK), `report_pdf_path`, `generated_by` (FK), `summary`, `created_at`.
13. **`model_registry`:** `id`, `model_name`, `task` (`classification`, `detection`, `segmentation`), `architecture`, `weights_path`, `mAP_or_mIoU`, `accuracy`, `training_dataset`, `created_at`.

---

## 8. Implementation Roadmap (Phases 1 to 7)

```mermaid
gantt
    title HydroInspect Development Roadmap
    dateFormat  YYYY-MM-DD
    section Phase 1: Foundation & Datasets
    Dataset Registry & Preprocessing      :p1_1, 2026-11-01, 1d
    Baseline Models & Training Scripts   :p1_2, 2026-11-01, 1d
    section Phase 2: Core Platform
    FastAPI Core, DB Schemas & Auth       :p2_1, after p1_2, 1d
    Asset & Component Management API     :p2_2, after p2_1, 1d
    React 19 Enterprise UI & Dashboard   :p2_3, after p2_2, 1d
    section Phase 3: Vision & Intelligence
    Unified CV Inference & Morphometrics :p3_1, after p2_3, 1d
    Longitudinal SIFT/ORB Registration   :p3_2, after p3_1, 1d
    section Phase 4: RAG Knowledge Base
    CWC/DRIP Parsing & Hybrid RAG        :p4_1, after p3_2, 1d
    Technical Assistant UI & Citations   :p4_2, after p4_1, 1d
    section Phase 5: Agentic AI
    8 Explicit Tools & Orchestrator      :p5_1, after p4_2, 1d
    Audit Trail & Trace Logging          :p5_2, after p5_1, 1d
    section Phase 6: PDF Reports & Eval
    ReportLab PDF Generator              :p6_1, after p5_2, 1d
    Research Evaluation & Ablation Suite :p6_2, after p6_1, 1d
    section Phase 7: Verification & Polishing
    End-to-End Testing & Verification    :p7_1, after p6_2, 1d
```

- **Phase 1: Foundation & Dataset Analysis**
  - Dataset registry and annotation converter scripts (YOLO $\leftrightarrow$ Pascal VOC $\leftrightarrow$ COCO $\leftrightarrow$ PNG masks).
  - Data splits (70% train, 15% val, 15% test) without image leakage.
  - Model baselines: ResNet/MobileNet classifier, YOLO defect detector, U-Net / Attention U-Net / CNN-Transformer hybrid segmentation.
- **Phase 2: Core Inspection Platform**
  - FastAPI backend structure with JWT authentication and Role-Based Access Control (RBAC).
  - Database migrations and seed fixtures for Indian Hydropower Assets (Bhakra, Idukki, Tehri, Sardar Sarovar) and their critical components.
  - Modern React enterprise dashboard with real-time database stats.
- **Phase 3: Inspection Intelligence & Measurement**
  - Image ingestion with multi-stage AI inference.
  - Morphological quantification: skeletonization, pixel length, maximum aperture, area.
  - Spatial registration engine using SIFT/ORB and RANSAC homography, calculating visual progression and uncertainty gating.
- **Phase 4: RAG Knowledge Base**
  - Curated CWC and DRIP dam inspection documents and guidelines.
  - Paragraph/sentence-aware chunking with section, document, authority, original-page, and tag metadata.
  - Versioned local TF-IDF/BM25 indexes with source-hash invalidation, existing 55:45 cosine/IDF-weighted lexical production retrieval, and E1-E4 comparison.
- **Phase 5: Agentic Inspection Copilot**
  - Implementation of 8 deterministic tools.
  - ReAct orchestrator capable of synthesizing visual detections, historical comparisons, and technical guidelines into structured decision support.
- **Phase 6: Professional PDF Reporting & Research Evaluation**
  - Automated PDF report generator with visual side-by-side evidence, defect metrics, CWC citations, and safety disclaimers.
  - Vision evaluation metrics plus RAG groundedness/citation/unsupported-claim metrics and TC Precision@5, Recall@5, MRR, and citation accuracy where labels are available.
- **Phase 7: End-to-End System Testing & Verification**
  - Cross-module integration tests, API latency benchmarks, and complete documentation.

---

*This document serves as the binding architectural contract for HydroInspect development.*
