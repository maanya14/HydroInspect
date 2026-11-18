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

export interface VisionAnalysis {
  id: number;
  image_id: number;
  classifier_model: string;
  crack_probability: number;
  non_crack_probability: number;
  has_visible_defect: boolean;
  detector_model: string;
  segmenter_model: string;
  pipeline_status: string;
}

export interface VisionClassification {
  id: number;
  image_id: number;
  model_id: string;
  model_name: string;
  predicted_class: 'CRACK' | 'NO_CRACK';
  confidence: number;
  crack_probability: number;
  no_crack_probability: number;
  crack_threshold: number;
}

export interface ImageSegmentationMeasurements {
  pixel_area: number;
  pixel_length: number;
  pixel_max_width: number;
  pixel_mean_width?: number;
  pixel_perimeter?: number;
  is_calibrated: boolean;
  scale_mm_per_pixel?: number | null;
  metric_length_mm?: number | null;
  metric_max_width_mm?: number | null;
  metric_area_cm2?: number | null;
  calibration_status?: string;
  bounding_box?: number[];
}

export interface ImageSegmentation {
  id: number;
  image_id: number;
  model_id: string;
  model_name: string;
  mask_path: string;
  overlay_path: string;
  pixel_count: number;
  defect_percentages: { crack: number; spalling: number; total_defect: number };
  class_pixel_counts: { background: number; crack: number; spalling: number };
  measurements: ImageSegmentationMeasurements;
  inference_time_ms: number;
  image_size: { width: number; height: number };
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
  vision_analysis?: VisionAnalysis;
  classifications: VisionClassification[];
  segmentation_result?: ImageSegmentation;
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
  verified_defects: number;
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
  keypoints_prev: number;
  keypoints_curr: number;
  raw_match_count: number;
  good_match_count: number;
  ransac_attempted: boolean;
  inlier_ratio: number;
  median_reprojection_error: number | null;
  inlier_coverage: number;
  homography_validated: boolean;
  feature_detector: string;
  lowe_ratio: number;
  ransac_threshold: number;
  min_match_count: number;
  preprocessing: string;
  area_change_percentage: number | null;
  previous_area_pixels: number | null;
  current_area_pixels: number | null;
  diff_mask_url?: string;
  aligned_image_url?: string;
  uncertainty_warning?: string;
  progression_trend: string;
  metric_warning?: string;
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

export interface RAGEvaluationResponse {
  dataset_name: string;
  dataset_version: string;
  sample_count: number;
  retrieval_top_k: number;
  knowledge_base_sections: number;
  knowledge_base_chunks: number;
  metrics: {
    groundedness: number | null;
    citation_accuracy: number;
    unsupported_claim_rate: number | null;
    retrieval_recall: number;
  };
  methodology: {
    groundedness: string;
    citation_accuracy: string;
    unsupported_claim_rate: string;
    retrieval_recall: string;
  };
  retrieval_benchmark: {
    dataset_name: string;
    dataset_version: string;
    case_count: number;
    case_ids: string[];
    unavailable_cases: Array<{ id: string; reason: string }>;
    case_notes: Array<{ id: string; note: string }>;
    top_k: number;
    relevance_unit: string;
    metrics: {
      precision_at_5: number;
      recall_at_5: number;
      mrr: number;
      citation_accuracy: number;
    };
    methodology: {
      precision_at_5: string;
      recall_at_5: string;
      mrr: string;
      citation_accuracy: string;
    };
  };
  retrieval_variant_benchmark: {
    dataset_name: string;
    dataset_version: string;
    case_count: number;
    case_ids: string[];
    unavailable_cases: Array<{ id: string; reason: string }>;
    case_notes: Array<{ id: string; note: string }>;
    top_k: number;
    latency_repeats_per_query: number;
    production_default: string;
    best_observed_variant: string;
    relevance_unit: string;
    latency_methodology: string;
    citation_methodology: string;
    selection_methodology: string;
    variants: Array<{
      id: string;
      name: string;
      fusion: string;
      metrics: {
        precision_at_5: number;
        recall_at_5: number;
        mrr: number;
        citation_accuracy: number;
        retrieval_latency_ms: number;
      };
    }>;
  };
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
    inspection_id?: number;
    evidence_media?: Array<{
      image_id: number;
      file_path: string;
      classification?: {
        classifier_model: string;
        crack_probability: number;
        non_crack_probability: number;
        has_visible_defect: boolean;
      } | null;
      classifications?: Array<{
        model_id: string;
        model_name: string;
        predicted_class: 'CRACK' | 'NO_CRACK';
        confidence: number;
        crack_probability: number;
        no_crack_probability: number;
      }>;
      localization_overlay_path?: string | null;
      segmentation_result?: {
        model_id: string;
        model_name: string;
        mask_path: string;
        overlay_path: string;
        defect_percentages: { crack: number; spalling: number; total_defect: number };
        class_pixel_counts: { background: number; crack: number; spalling: number };
        measurements: Record<string, number | boolean | string | null>;
        inference_time_ms: number;
      } | null;
      defects: Array<{
        id: number;
        defect_class: string;
        confidence: number;
        bbox: number[];
        mask_path?: string | null;
        overlay_path?: string | null;
        pixel_count?: number | null;
        measurement?: {
          pixel_length: number;
          metric_length_mm?: number | null;
          pixel_max_width: number;
          metric_max_width_mm?: number | null;
          severity_classification: string;
          is_calibrated: boolean;
        } | null;
      }>;
    }>;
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
  best_epoch?: number;
  train_loss?: number;
  best_validation_defect_mIoU?: number;
  best_validation_dice?: number;
  metric_scope?: string;
  confusion_matrix?: Record<string, number>;
  per_class?: Record<string, any>;
}

export interface DetectionBenchmarkMetricSet {
  precision: number | null;
  recall: number | null;
  map50: number | null;
  map50_95: number | null;
}

export interface DetectionBenchmarkHistoryPoint {
  epoch: number;
  train_box_loss: number | null;
  train_classification_loss: number | null;
  train_dfl_loss: number | null;
  validation_box_loss: number | null;
  validation_classification_loss: number | null;
  validation_dfl_loss: number | null;
  precision: number | null;
  recall: number | null;
  map50: number | null;
  map50_95: number | null;
}

export interface DetectionBenchmarkVisualization {
  title: string;
  available: boolean;
  url: string | null;
  message: string | null;
}

export interface DetectionBenchmarkModel {
  id: string;
  model_name: string;
  architecture: string;
  parameters: number | null;
  parameter_message: string | null;
  test_metrics: DetectionBenchmarkMetricSet;
  metric_scope: string | null;
  test_images: number | null;
  split_fingerprint_sha256: string | null;
  training_epochs: number | null;
  training_time_s: number | null;
  checkpoint_file: string | null;
  checkpoint_available: boolean;
  training_info: {
    dataset: string | null;
    image_size: number | null;
    batch_size: number | null;
    optimizer: string | null;
    seed: number | null;
    training_config_file: string | null;
    history_file: string | null;
  };
  validation_metrics: DetectionBenchmarkMetricSet | null;
  validation_epoch: number | null;
  history: DetectionBenchmarkHistoryPoint[];
  visualizations: Record<string, DetectionBenchmarkVisualization>;
}

export interface DetectionBenchmarkResponse {
  models: DetectionBenchmarkModel[];
  comparison: {
    comparable: boolean;
    reason: string;
    winners: Record<string, { title: string; model_ids: string[] }>;
  };
  experiment_source: string | null;
  source_files: Record<string, { available: boolean; used?: boolean; path?: string }>;
  message: string | null;
}

export interface SegmentationModel {
  id: string;
  name: string;
  checkpoint: string;
  available: boolean;
  loaded: boolean;
}

export interface SegmentationPrediction {
  model_id: string;
  model_name: string;
  mask_url: string;
  overlay_url: string;
  defect_percentages: { crack: number; spalling: number; total_defect: number };
  class_pixel_counts: { background: number; crack: number; spalling: number };
  inference_time_ms: number;
  image_size: { width: number; height: number };
}

export interface DefectDetection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number];
  bbox_pixels: [number, number, number, number];
}

export interface DetectionPrediction {
  model_id: string;
  model_name: string;
  checkpoint: string;
  class_mapping: Record<string, string>;
  detections: DefectDetection[];
  detection_count: number;
  annotated_image_url: string;
  image_size: { width: number; height: number };
  inference_time_ms: number;
}

export interface DetectionModel {
  id: string;
  name: string;
  checkpoint: string;
  available: boolean;
  loaded: boolean;
}

export interface DetectionModelStatus {
  default_model_id: string;
  models: DetectionModel[];
}

export interface ClassificationPerClass {
  class_name: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ClassificationEpochRecord {
  epoch: number;
  train_loss: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  crack_threshold: number;
  per_class: ClassificationPerClass[];
  confusion_matrix: number[][];
}
