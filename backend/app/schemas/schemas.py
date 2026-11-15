"""
HydroInspect - Pydantic Request & Response Schemas
Provides strict type-safety, validation, and serialization across all API endpoints.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ==========================================
# AUTH SCHEMAS
# ==========================================

class UserLogin(BaseModel):
    email: str
    password: str


class UserCreate(BaseModel):
    email: str
    password: str
    full_name: str
    role: Optional[str] = "inspector"
    organization: Optional[str] = "Central Water Commission"


class UserResponse(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    organization: str
    is_active: bool

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


# ==========================================
# ASSET & COMPONENT SCHEMAS
# ==========================================

class ComponentCreate(BaseModel):
    name: str
    component_type: str
    identifier_code: str
    material: Optional[str] = "Mass Concrete"
    elevation_level: Optional[float] = None
    description: Optional[str] = None


class ComponentResponse(BaseModel):
    id: int
    asset_id: int
    name: str
    component_type: str
    identifier_code: str
    material: str
    elevation_level: Optional[float]
    description: Optional[str]

    class Config:
        from_attributes = True


class AssetCreate(BaseModel):
    name: str
    asset_type: Optional[str] = "Concrete Gravity Dam"
    location: str
    river_basin: Optional[str] = "Ganga / Indus / Godavari"
    height_meters: float
    crest_length_meters: float
    commissioning_year: int
    description: Optional[str] = None


class AssetResponse(BaseModel):
    id: int
    name: str
    asset_type: str
    location: str
    river_basin: str
    height_meters: float
    crest_length_meters: float
    commissioning_year: int
    description: Optional[str]
    components: List[ComponentResponse] = []

    class Config:
        from_attributes = True


# ==========================================
# INSPECTION & DEFECT SCHEMAS
# ==========================================

class DefectMeasurementResponse(BaseModel):
    id: int
    pixel_area: int
    pixel_length: float
    pixel_max_width: float
    pixel_mean_width: Optional[float]
    pixel_perimeter: Optional[float]
    is_calibrated: bool
    scale_mm_per_pixel: Optional[float]
    metric_length_mm: Optional[float]
    metric_max_width_mm: Optional[float]
    metric_area_cm2: Optional[float]
    severity_classification: str

    class Config:
        from_attributes = True


class SegmentationResponse(BaseModel):
    id: int
    mask_path: str
    overlay_path: Optional[str]
    pixel_count: int
    iou_score: float
    model_architecture: str

    class Config:
        from_attributes = True


class DefectResponse(BaseModel):
    id: int
    image_id: int
    defect_class: str
    confidence: float
    bbox_xmin: float
    bbox_ymin: float
    bbox_xmax: float
    bbox_ymax: float
    model_version: str
    inspector_verified: bool
    inspector_comment: Optional[str]
    measurement: Optional[DefectMeasurementResponse] = None
    segmentation: Optional[SegmentationResponse] = None

    class Config:
        from_attributes = True


class VisionAnalysisResponse(BaseModel):
    id: int
    image_id: int
    classifier_model: str
    crack_probability: float
    non_crack_probability: float
    has_visible_defect: bool
    detector_model: str
    segmenter_model: str
    pipeline_status: str

    class Config:
        from_attributes = True


class VisionClassificationResponse(BaseModel):
    id: int
    image_id: int
    model_id: str
    model_name: str
    predicted_class: str
    confidence: float
    crack_probability: float
    no_crack_probability: float
    crack_threshold: float

    class Config:
        from_attributes = True


class ImageSegmentationResponse(BaseModel):
    id: int
    image_id: int
    model_id: str
    model_name: str
    mask_path: str
    overlay_path: str
    pixel_count: int
    defect_percentages: Dict[str, float]
    class_pixel_counts: Dict[str, int]
    measurements: Dict[str, Any]
    inference_time_ms: float
    image_size: Dict[str, int]

    class Config:
        from_attributes = True


class InspectionImageResponse(BaseModel):
    id: int
    inspection_id: int
    file_path: str
    thumbnail_path: Optional[str]
    width: int
    height: int
    is_calibrated: bool
    scale_mm_per_pixel: Optional[float]
    vision_analysis: Optional[VisionAnalysisResponse] = None
    classifications: List[VisionClassificationResponse] = []
    segmentation_result: Optional[ImageSegmentationResponse] = None
    defects: List[DefectResponse] = []

    class Config:
        from_attributes = True


class InspectionResponse(BaseModel):
    id: int
    asset_id: int
    component_id: int
    inspector_id: int
    inspection_date: str
    inspection_cycle: str
    status: str
    weather_condition: str
    notes: Optional[str]
    asset_name: Optional[str] = None
    component_name: Optional[str] = None
    images: List[InspectionImageResponse] = []

    class Config:
        from_attributes = True


# ==========================================
# DASHBOARD SCHEMAS
# ==========================================

class DashboardStatsResponse(BaseModel):
    total_assets: int
    total_components: int
    total_inspections: int
    total_defects: int
    verified_defects: int
    pending_reviews: int
    defect_distribution: Dict[str, int]
    severity_distribution: Dict[str, int]
    recent_inspections: List[Dict[str, Any]]


# ==========================================
# COMPARISON SCHEMAS
# ==========================================

class ComparisonRequest(BaseModel):
    ref_inspection_id: int
    target_inspection_id: int
    component_id: int


class ComparisonResponse(BaseModel):
    id: Optional[int] = None
    ref_inspection_id: int
    target_inspection_id: int
    component_id: int
    alignment_status: str
    alignment_quality: str
    inliers_count: int
    total_matches: int
    keypoints_prev: int
    keypoints_curr: int
    raw_match_count: int
    good_match_count: int
    ransac_attempted: bool
    inlier_ratio: float
    median_reprojection_error: Optional[float]
    inlier_coverage: float
    homography_validated: bool
    feature_detector: str
    lowe_ratio: float
    ransac_threshold: float
    min_match_count: int
    preprocessing: str
    area_change_percentage: Optional[float]
    previous_area_pixels: Optional[int]
    current_area_pixels: Optional[int]
    diff_mask_url: Optional[str] = None
    aligned_image_url: Optional[str] = None
    uncertainty_warning: Optional[str] = None
    progression_trend: str
    metric_warning: Optional[str] = None


# ==========================================
# RAG SCHEMAS
# ==========================================

class RAGQueryRequest(BaseModel):
    query: str
    defect_type: Optional[str] = None
    component_type: Optional[str] = None


class CitationItem(BaseModel):
    score: float
    citation: str
    document_title: str
    authority: str
    section_name: str
    page_number: int
    excerpt: str


class RAGResponse(BaseModel):
    answer_type: str
    answer: str
    citations: List[str]
    evidence_excerpts: List[CitationItem] = []
    top_score: Optional[float] = None
    disclaimer: str


# ==========================================
# AGENT SCHEMAS
# ==========================================

class AgentQueryRequest(BaseModel):
    query: str
    asset_id: Optional[int] = None
    component_id: Optional[int] = None
    inspection_id: Optional[int] = None


class ToolAuditItem(BaseModel):
    timestamp: str
    tool_name: str
    inputs: Dict[str, Any]
    output_summary: str
    status: str


class AgentResponse(BaseModel):
    query: str
    execution_time_seconds: float
    structured_response: Dict[str, Any]
    audit_trail: List[ToolAuditItem]
    report_generation_available: bool
