export interface User {
  id: number;
  email: string;
  full_name: string;
  role: 'inspector' | 'admin';
  organization: string;
  is_active: boolean;
}

export interface Component {
  id: number;
  asset_id: number;
  name: string;
  component_type: string;
  identifier_code: string;
  material: string;
  elevation_level?: number;
  description?: string;
}

export interface Asset {
  id: number;
  name: string;
  asset_type: string;
  location: string;
  river_basin: string;
  height_meters: number;
  crest_length_meters: number;
  commissioning_year: number;
  description?: string;
  components: Component[];
}

export interface DefectMeasurement {
  id: number;
  pixel_area: number;
  pixel_length: number;
  pixel_max_width: number;
  pixel_mean_width?: number;
  pixel_perimeter?: number;
  is_calibrated: boolean;
  scale_mm_per_pixel?: number;
  metric_length_mm?: number;
  metric_max_width_mm?: number;
  metric_area_cm2?: number;
  severity_classification: string;
}

export interface SegmentationResult {
  id: number;
  mask_path: string;
  overlay_path?: string;
  pixel_count: number;
  iou_score: number;
  model_architecture: string;
}

export interface DetectedDefect {
  id: number;
  image_id: number;
  defect_class: string;
  confidence: number;
  bbox_xmin: number;
  bbox_ymin: number;
  bbox_xmax: number;
  bbox_ymax: number;
  model_version: string;
  inspector_verified: boolean;
  inspector_comment?: string;
  measurement?: DefectMeasurement;
  segmentation?: SegmentationResult;
}

export interface InspectionImage {
  id: number;
  inspection_id: number;
  file_path: string;
  thumbnail_path?: string;
  width: number;
  height: number;
  is_calibrated: boolean;
  scale_mm_per_pixel?: number;
  defects: DetectedDefect[];
}

export interface Inspection {
  id: number;
  asset_id: number;
  component_id: number;
  inspector_id: number;
  inspection_date: string;
  inspection_cycle: string;
  status: 'completed' | 'pending_review';
  weather_condition: string;
  notes?: string;
  asset_name?: string;
  component_name?: string;
  images: InspectionImage[];
}

export interface DashboardStats {
  total_assets: number;
  total_components: number;
  total_inspections: number;
  total_defects: number;
  pending_reviews: number;
  defect_distribution: Record<string, number>;
  severity_distribution: Record<string, number>;
  recent_inspections: Array<{
    id: number;
    asset_name: string;
    component_name: string;
    inspection_date: string;
    inspection_cycle: string;
    status: string;
    defect_count: number;
    inspector_name: string;
  }>;
}

export interface ComparisonResult {
  id?: number;
  ref_inspection_id: number;
  target_inspection_id: number;
  component_id: number;
  alignment_status: 'SUCCESS' | 'UNCERTAIN' | 'FAILED';
  alignment_quality: 'HIGH' | 'MODERATE' | 'LOW';
  inliers_count: number;
  total_matches: number;
  area_change_percentage: number;
  previous_area_pixels: number;
  current_area_pixels: number;
  diff_mask_url?: string;
  aligned_image_url?: string;
  uncertainty_warning?: string;
  progression_trend: string;
}

export interface CitationItem {
  score: number;
  citation: string;
  document_title: string;
  authority: string;
  section_name: string;
  page_number: number;
  excerpt: string;
}

export interface RAGResponse {
  answer_type: string;
  answer: string;
  citations: string[];
  evidence_excerpts: CitationItem[];
  top_score?: number;
  disclaimer: string;
}

export interface ToolAuditItem {
  timestamp: string;
  tool_name: string;
  inputs: Record<string, any>;
  output_summary: string;
  status: string;
}

export interface AgentResponse {
  query: string;
  execution_time_seconds: number;
  structured_response: {
    component_analyzed: string;
    visual_observations: string[];
    historical_evidence: string[];
    regulatory_guidance: string[];
    citations: string[];
    suggested_actions: string[];
    statutory_safety_disclaimer: string;
  };
  audit_trail: ToolAuditItem[];
  report_generation_available: boolean;
}

export interface ModelExperiment {
  model_name: string;
  task: 'classification' | 'segmentation' | 'detection';
  architecture: string;
  dataset: string;
  epochs: number;
  training_time_s: number;
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1_score?: number;
  mIoU?: number;
  dice_coefficient?: number;
  pixel_precision?: number;
  pixel_recall?: number;
  mAP50?: number;
  mAP50_95?: number;
  checkpoint_file: string;
  confusion_matrix?: Record<string, number>;
  per_class?: Record<string, any>;
}
