"""
HydroInspect - Unified Relational Database Entities
Entities:
- User (Role-based: inspector, admin)
- Asset (Concrete dams, reservoirs, barrages)
- Component (Spillways, Galleries, Crest, Stilling basins)
- Inspection (Inspection events, status, dates)
- InspectionImage (Raw photos, thumbnails, resolution, calibration metadata)
- DetectedDefect (Bounding boxes, confidence, class)
- SegmentationResult (Binary/multiclass masks, mIoU)
- DefectMeasurement (Pixel & metric length, aperture, area)
- InspectionComparison (Longitudinal SIFT alignment, difference maps, area changes)
- GeneratedReport (PDF reports, summaries)
"""

from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text, JSON
from sqlalchemy.orm import relationship
from backend.app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=False)
    role = Column(String(50), default="inspector")  # "inspector", "admin"
    organization = Column(String(255), default="Central Water Commission")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    inspections = relationship("Inspection", back_populates="inspector")


class Asset(Base):
    __tablename__ = "assets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), index=True, nullable=False)
    asset_type = Column(String(100), default="Concrete Gravity Dam")
    location = Column(String(255), nullable=False)
    river_basin = Column(String(255), default="Indus / Ganga / Cauvery")
    height_meters = Column(Float, nullable=False)
    crest_length_meters = Column(Float, nullable=False)
    commissioning_year = Column(Integer, nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    components = relationship("Component", back_populates="asset", cascade="all, delete-orphan")
    inspections = relationship("Inspection", back_populates="asset", cascade="all, delete-orphan")


class Component(Base):
    __tablename__ = "components"

    id = Column(Integer, primary_key=True, index=True)
    asset_id = Column(Integer, ForeignKey("assets.id"), nullable=False)
    name = Column(String(255), nullable=False)
    component_type = Column(String(100), nullable=False)  # "Spillway", "Gallery", "Crest", "Downstream Face", "Stilling Basin"
    identifier_code = Column(String(50), unique=True, index=True, nullable=False)
    material = Column(String(100), default="Mass Concrete")
    elevation_level = Column(Float, nullable=True)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    asset = relationship("Asset", back_populates="components")
    inspections = relationship("Inspection", back_populates="component")


class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)
    asset_id = Column(Integer, ForeignKey("assets.id"), nullable=False)
    component_id = Column(Integer, ForeignKey("components.id"), nullable=False)
    inspector_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    inspection_date = Column(String(50), nullable=False)  # ISO string YYYY-MM-DD
    inspection_cycle = Column(String(50), default="Pre-Monsoon")  # "Pre-Monsoon", "Post-Monsoon", "Special"
    status = Column(String(50), default="completed")  # "completed", "pending_review"
    weather_condition = Column(String(100), default="Clear / Dry")
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    asset = relationship("Asset", back_populates="inspections")
    component = relationship("Component", back_populates="inspections")
    inspector = relationship("User", back_populates="inspections")
    images = relationship("InspectionImage", back_populates="inspection", cascade="all, delete-orphan")
    reports = relationship("GeneratedReport", back_populates="inspection", cascade="all, delete-orphan")


class InspectionImage(Base):
    __tablename__ = "inspection_images"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id"), nullable=False)
    file_path = Column(String(500), nullable=False)
    thumbnail_path = Column(String(500), nullable=True)
    width = Column(Integer, default=640)
    height = Column(Integer, default=640)
    is_calibrated = Column(Boolean, default=False)
    scale_mm_per_pixel = Column(Float, nullable=True)
    calibration_reference = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    inspection = relationship("Inspection", back_populates="images")
    defects = relationship("DetectedDefect", back_populates="image", cascade="all, delete-orphan")
    vision_analysis = relationship("VisionAnalysis", back_populates="image", uselist=False, cascade="all, delete-orphan")
    classifications = relationship("VisionClassification", back_populates="image", cascade="all, delete-orphan")
    segmentation_result = relationship("ImageSegmentation", back_populates="image", uselist=False, cascade="all, delete-orphan")


class VisionAnalysis(Base):
    """Image-level model evidence retained for auditable Copilot retrieval."""
    __tablename__ = "vision_analyses"

    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("inspection_images.id"), nullable=False, unique=True)
    classifier_model = Column(String(100), nullable=False)
    crack_probability = Column(Float, nullable=False)
    non_crack_probability = Column(Float, nullable=False)
    has_visible_defect = Column(Boolean, nullable=False)
    detector_model = Column(String(100), nullable=False)
    segmenter_model = Column(String(100), nullable=False)
    pipeline_status = Column(String(50), nullable=False, default="completed")
    created_at = Column(DateTime, default=datetime.utcnow)

    image = relationship("InspectionImage", back_populates="vision_analysis")


class VisionClassification(Base):
    """Independent binary classifier result for one model and image."""
    __tablename__ = "vision_classifications"

    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("inspection_images.id"), nullable=False)
    model_id = Column(String(100), nullable=False)
    model_name = Column(String(100), nullable=False)
    predicted_class = Column(String(20), nullable=False)
    confidence = Column(Float, nullable=False)
    crack_probability = Column(Float, nullable=False)
    no_crack_probability = Column(Float, nullable=False)
    crack_threshold = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    image = relationship("InspectionImage", back_populates="classifications")


class ImageSegmentation(Base):
    """Independent full-image, three-class segmentation prediction."""
    __tablename__ = "image_segmentations"

    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("inspection_images.id"), nullable=False, unique=True)
    model_id = Column(String(100), nullable=False)
    model_name = Column(String(150), nullable=False)
    localization_overlay_path = Column(String(500), nullable=False)
    mask_path = Column(String(500), nullable=False)
    overlay_path = Column(String(500), nullable=False)
    pixel_count = Column(Integer, nullable=False)
    defect_percentages = Column(JSON, nullable=False)
    class_pixel_counts = Column(JSON, nullable=False)
    measurements = Column(JSON, nullable=False)
    inference_time_ms = Column(Float, nullable=False)
    image_size = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    image = relationship("InspectionImage", back_populates="segmentation_result")


class DetectedDefect(Base):
    __tablename__ = "detected_defects"

    id = Column(Integer, primary_key=True, index=True)
    image_id = Column(Integer, ForeignKey("inspection_images.id"), nullable=False)
    defect_class = Column(String(100), nullable=False)  # "crack", "spalling"
    confidence = Column(Float, nullable=False)
    bbox_xmin = Column(Float, nullable=False)  # Normalized 0..1
    bbox_ymin = Column(Float, nullable=False)
    bbox_xmax = Column(Float, nullable=False)
    bbox_ymax = Column(Float, nullable=False)
    model_version = Column(String(100), default="DefectDetector-FPN v1.0")
    inspector_verified = Column(Boolean, default=False)
    inspector_comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    image = relationship("InspectionImage", back_populates="defects")
    segmentation = relationship("SegmentationResult", back_populates="defect", uselist=False, cascade="all, delete-orphan")
    measurement = relationship("DefectMeasurement", back_populates="defect", uselist=False, cascade="all, delete-orphan")


class SegmentationResult(Base):
    __tablename__ = "segmentation_results"

    id = Column(Integer, primary_key=True, index=True)
    defect_id = Column(Integer, ForeignKey("detected_defects.id"), nullable=False)
    mask_path = Column(String(500), nullable=False)
    overlay_path = Column(String(500), nullable=True)
    pixel_count = Column(Integer, nullable=False)
    iou_score = Column(Float, default=0.88)
    model_architecture = Column(String(100), default="HybridCrackTrNet")
    created_at = Column(DateTime, default=datetime.utcnow)

    defect = relationship("DetectedDefect", back_populates="segmentation")


class DefectMeasurement(Base):
    __tablename__ = "defect_measurements"

    id = Column(Integer, primary_key=True, index=True)
    defect_id = Column(Integer, ForeignKey("detected_defects.id"), nullable=False)
    pixel_area = Column(Integer, nullable=False)
    pixel_length = Column(Float, nullable=False)
    pixel_max_width = Column(Float, nullable=False)
    pixel_mean_width = Column(Float, nullable=True)
    pixel_perimeter = Column(Float, nullable=True)
    is_calibrated = Column(Boolean, default=False)
    scale_mm_per_pixel = Column(Float, nullable=True)
    metric_length_mm = Column(Float, nullable=True)
    metric_max_width_mm = Column(Float, nullable=True)
    metric_area_cm2 = Column(Float, nullable=True)
    severity_classification = Column(String(100), default="Moderate (0.5mm - 2.0mm)")
    created_at = Column(DateTime, default=datetime.utcnow)

    defect = relationship("DetectedDefect", back_populates="measurement")


class InspectionComparison(Base):
    __tablename__ = "inspection_comparisons"

    id = Column(Integer, primary_key=True, index=True)
    ref_inspection_id = Column(Integer, ForeignKey("inspections.id"), nullable=False)
    target_inspection_id = Column(Integer, ForeignKey("inspections.id"), nullable=False)
    component_id = Column(Integer, ForeignKey("components.id"), nullable=False)
    alignment_status = Column(String(50), default="SUCCESS")  # "SUCCESS", "UNCERTAIN", "FAILED"
    alignment_quality = Column(String(50), default="HIGH")  # "HIGH", "MODERATE", "LOW"
    inliers_count = Column(Integer, default=0)
    total_matches = Column(Integer, default=0)
    area_change_percentage = Column(Float, default=0.0)
    previous_area_pixels = Column(Integer, default=0)
    current_area_pixels = Column(Integer, default=0)
    diff_mask_path = Column(String(500), nullable=True)
    aligned_image_path = Column(String(500), nullable=True)
    uncertainty_warning = Column(Text, nullable=True)
    progression_trend = Column(String(255), default="Stable")
    created_at = Column(DateTime, default=datetime.utcnow)


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id"), nullable=False)
    report_title = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    generated_by = Column(String(255), default="Er. Rajesh Verma")
    summary = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    inspection = relationship("Inspection", back_populates="reports")
