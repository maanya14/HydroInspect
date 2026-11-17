import {
  User, Asset, Component, Inspection, DashboardStats,
  ComparisonResult, RAGResponse, AgentResponse, ModelExperiment, SegmentationModel, SegmentationPrediction,
  ClassificationEpochRecord, DetectionModelStatus, DetectionPrediction, DetectionBenchmarkResponse,
  RAGEvaluationResponse
} from '../types';

const API_BASE = '/api';

export const api = {
  // 1. Auth
  async login(email: string, password: string): Promise<{ access_token: string; user: User }> {
    const res = await fetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  // 2. Dashboard
  async getDashboardStats(): Promise<DashboardStats> {
    const res = await fetch(`${API_BASE}/dashboard/stats`);
    if (!res.ok) throw new Error('Failed to fetch dashboard stats');
    return res.json();
  },

  // 3. Assets
  async getAssets(): Promise<Asset[]> {
    const res = await fetch(`${API_BASE}/assets`);
    if (!res.ok) throw new Error('Failed to fetch assets');
    return res.json();
  },

  async createAsset(asset: Partial<Asset>): Promise<Asset> {
    const res = await fetch(`${API_BASE}/assets`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(asset),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async getComponents(assetId: number): Promise<Component[]> {
    const res = await fetch(`${API_BASE}/assets/${assetId}/components`);
    if (!res.ok) throw new Error('Failed to fetch components');
    return res.json();
  },

  async createComponent(assetId: number, comp: Partial<Component>): Promise<Component> {
    const res = await fetch(`${API_BASE}/assets/${assetId}/components`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(comp),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  // 4. Inspections
  async getInspections(assetId?: number, componentId?: number): Promise<Inspection[]> {
    let url = `${API_BASE}/inspections`;
    const params = new URLSearchParams();
    if (assetId) params.append('asset_id', assetId.toString());
    if (componentId) params.append('component_id', componentId.toString());
    if (params.toString()) url += `?${params.toString()}`;

    const res = await fetch(url);
    if (!res.ok) throw new Error('Failed to fetch inspections');
    return res.json();
  },

  async getInspection(id: number): Promise<Inspection> {
    const res = await fetch(`${API_BASE}/inspections/${id}`);
    if (!res.ok) throw new Error('Failed to fetch inspection details');
    return res.json();
  },

  async deleteInspection(id: number): Promise<void> {
    const res = await fetch(`${API_BASE}/inspections/${id}`, { method: 'DELETE' });
    if (!res.ok) throw new Error(await res.text());
  },

  async uploadInspection(formData: FormData): Promise<Inspection> {
    const res = await fetch(`${API_BASE}/inspections/upload`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async verifyDefect(inspectionId: number, defectId: number, verified: boolean, comment?: string): Promise<any> {
    const form = new FormData();
    form.append('verified', verified.toString());
    if (comment) form.append('comment', comment);

    const res = await fetch(`${API_BASE}/inspections/${inspectionId}/defects/${defectId}/verify`, {
      method: 'PUT',
      body: form,
    });
    if (!res.ok) throw new Error('Failed to verify defect');
    return res.json();
  },

  // 5. Comparison
  async compareInspections(refId: number, targetId: number, compId: number): Promise<ComparisonResult> {
    const res = await fetch(`${API_BASE}/comparison/align`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ref_inspection_id: refId,
        target_inspection_id: targetId,
        component_id: compId,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  // 6. RAG
  async queryRAG(query: string, defectType?: string, componentType?: string): Promise<RAGResponse> {
    const res = await fetch(`${API_BASE}/rag/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, defect_type: defectType, component_type: componentType }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async getGuidelines(): Promise<any[]> {
    const res = await fetch(`${API_BASE}/rag/guidelines`);
    if (!res.ok) throw new Error('Failed to fetch guidelines list');
    return res.json();
  },

  async getRAGEvaluation(): Promise<RAGEvaluationResponse> {
    const res = await fetch(`${API_BASE}/rag/evaluation`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  // 7. Agent
  async queryAgent(query: string, assetId?: number, componentId?: number, inspectionId?: number): Promise<AgentResponse> {
    const res = await fetch(`${API_BASE}/agent/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        asset_id: assetId,
        component_id: componentId,
        inspection_id: inspectionId,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async uploadAndAnalyzeWithCopilot(formData: FormData): Promise<AgentResponse> {
    const res = await fetch(`${API_BASE}/agent/upload-and-analyze`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  // 8. Reports
  async generateReport(inspectionId: number): Promise<{ report_id: number; pdf_url: string; filename: string }> {
    const res = await fetch(`${API_BASE}/reports/generate/${inspectionId}`, {
      method: 'POST',
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async listReports(): Promise<any[]> {
    const res = await fetch(`${API_BASE}/reports`);
    if (!res.ok) throw new Error('Failed to list reports');
    return res.json();
  },

  // 9. Model Experiments & Research
  async getModelExperiments(): Promise<{ total_experiments: number; experiments: ModelExperiment[]; dataset_registry?: any }> {
    const res = await fetch(`${API_BASE}/models/experiments`);
    if (!res.ok) throw new Error('Failed to fetch model experiments');
    return res.json();
  },

  async getDetectionBenchmark(): Promise<DetectionBenchmarkResponse> {
    const res = await fetch(`${API_BASE}/models/detection-benchmark`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async getCurriculumBenchmark(): Promise<any> {
    const res = await fetch(`${API_BASE}/models/curriculum-benchmark`);
    if (!res.ok) throw new Error('Failed to fetch curriculum benchmark');
    return res.json();
  },

  async getClassificationHistory(modelId: string): Promise<ClassificationEpochRecord[]> {
    const res = await fetch(`${API_BASE}/models/classification-history/${modelId}`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async getAllClassificationHistories(): Promise<Record<string, ClassificationEpochRecord[]>> {
    const res = await fetch(`${API_BASE}/models/classification-histories`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  // 10. Trained segmentation models
  async getSegmentationModels(): Promise<{ device: string; class_mapping: Record<string, number>; models: SegmentationModel[] }> {
    const res = await fetch(`${API_BASE}/segmentation/models`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async predictSegmentation(file: File, modelId: string): Promise<SegmentationPrediction> {
    const form = new FormData();
    form.append('model_id', modelId);
    form.append('file', file);
    const res = await fetch(`${API_BASE}/segmentation/predict`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async compareSegmentation(file: File): Promise<{ device: string; class_mapping: Record<string, number>; results: SegmentationPrediction[] }> {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${API_BASE}/segmentation/compare`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async getDetectionModels(): Promise<DetectionModelStatus> {
    const res = await fetch(`${API_BASE}/detection/models`);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },

  async detectDefects(file: File, modelId = 'yolov8s_baseline'): Promise<DetectionPrediction> {
    const form = new FormData();
    form.append('file', file);
    form.append('model_id', modelId);
    const res = await fetch(`${API_BASE}/detection/predict`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }
};
