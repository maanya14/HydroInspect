import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { AgentResponse, Asset, Component, Inspection, ToolAuditItem } from '../types';
import {
  Bot, Send, CheckCircle2, AlertTriangle, FileText,
  Activity, ShieldAlert, BookOpen, Clock, ArrowRight, Sparkles,
  Upload, Eye, Layers, Ruler, Image as ImageIcon, CheckCircle, RefreshCw
} from 'lucide-react';

interface AgenticCopilotPageProps {
  onNavigateToReport: (inspectionId: number) => void;
  onNavigateToAssets: () => void;
}

export const AgenticCopilotPage: React.FC<AgenticCopilotPageProps> = ({ onNavigateToReport, onNavigateToAssets }) => {
  // Input mode: 'upload' (upload new image) or 'select' (choose existing inspection)
  const [mode, setMode] = useState<'upload' | 'select'>('upload');

  // Asset and Component selection
  const [assets, setAssets] = useState<Asset[]>([]);
  const [assetsLoading, setAssetsLoading] = useState(true);
  const [assetsError, setAssetsError] = useState<string | null>(null);
  const [selectedAssetId, setSelectedAssetId] = useState<number | undefined>(undefined);
  const [components, setComponents] = useState<Component[]>([]);
  const [componentsLoading, setComponentsLoading] = useState(false);
  const [componentsError, setComponentsError] = useState<string | null>(null);
  const [selectedComponentId, setSelectedComponentId] = useState<number | undefined>(undefined);
  const [inspections, setInspections] = useState<Inspection[]>([]);
  const [inspectionsError, setInspectionsError] = useState<string | null>(null);
  const [selectedInspectionId, setSelectedInspectionId] = useState<number | undefined>(undefined);

  // File Upload state
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [scaleMmPerPixel, setScaleMmPerPixel] = useState<number>(0.45);

  // Query & Execution state
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState<string>('');
  const [agentResponse, setAgentResponse] = useState<AgentResponse | null>(null);

  // Studio Display Mode for evidence: 'overlay' | 'mask' | 'original'
  const [displayMode, setDisplayMode] = useState<'overlay' | 'mask' | 'original'>('overlay');

  useEffect(() => {
    let active = true;
    api.getAssets().then((data) => {
      if (!active) return;
      setAssets(data);
      if (data.length > 0) {
        setSelectedAssetId(data[0].id);
      }
    }).catch((err) => {
      console.error('Failed to load dam assets', err);
      if (active) setAssetsError(err instanceof Error ? err.message : 'Failed to load dam assets.');
    }).finally(() => {
      if (active) setAssetsLoading(false);
    });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    let active = true;
    setComponents([]);
    setInspections([]);
    setSelectedComponentId(undefined);
    setSelectedInspectionId(undefined);
    setComponentsLoading(false);
    setComponentsError(null);
    setInspectionsError(null);
    if (!selectedAssetId) return () => { active = false; };

    setComponentsLoading(true);
    api.getComponents(selectedAssetId).then((comps) => {
      if (!active) return;
      setComponents(comps);
      if (comps.length > 0) setSelectedComponentId(comps[0].id);
    }).catch((err) => {
      console.error('Failed to load dam components', err);
      if (active) setComponentsError(err instanceof Error ? err.message : 'Failed to load components.');
    }).finally(() => {
      if (active) setComponentsLoading(false);
    });

    api.getInspections(selectedAssetId).then((insps) => {
      if (!active) return;
      setInspections(insps);
      if (insps.length > 0) setSelectedInspectionId(insps[0].id);
    }).catch((err) => {
      console.error('Failed to load inspections', err);
      if (active) setInspectionsError(err instanceof Error ? err.message : 'Failed to load inspections.');
    });
    return () => { active = false; };
  }, [selectedAssetId]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selected = e.target.files[0];
      setFile(selected);
      setPreviewUrl(URL.createObjectURL(selected));
    }
  };

  const handleRunUploadAndAnalyze = async (customPrompt?: string) => {
    if (!file) {
      alert('Please select or drag an image file first.');
      return;
    }

    const q = customPrompt || query;
    setLoading(true);
    setLoadingStep('Stage 1/5: Classifying concrete surface distress (MobileNetV3)...');

    try {
      const formData = new FormData();
      formData.append('file', file);
      if (q.trim()) {
        formData.append('query', q.trim());
      }
      if (selectedAssetId) {
        formData.append('asset_id', selectedAssetId.toString());
      }
      if (selectedComponentId) {
        formData.append('component_id', selectedComponentId.toString());
      }
      formData.append('scale_mm_per_pixel', scaleMmPerPixel.toString());

      setTimeout(() => setLoadingStep('Stage 2/5: Detecting defect bounding boxes (DefectDetector FPN)...'), 600);
      setTimeout(() => setLoadingStep('Stage 3/5: Generating pixel segmentation masks (HybridCrackTrNet)...'), 1300);
      setTimeout(() => setLoadingStep('Stage 4/5: Quantifying crack aperture & metric dimensions...'), 2000);
      setTimeout(() => setLoadingStep('Stage 5/5: Domain RAG retrieving authoritative CWC guidelines...'), 2700);

      const res = await api.uploadAndAnalyzeWithCopilot(formData);
      setAgentResponse(res);
      setDisplayMode('overlay');
    } catch (err: any) {
      alert(`AI Copilot Pipeline failed: ${err.message}`);
    } finally {
      setLoading(false);
      setLoadingStep('');
    }
  };

  const handleRunExistingInspection = async (customPrompt?: string) => {
    const q = customPrompt || query;
    if (!q.trim()) {
      alert('Please enter an engineering question or instruction.');
      return;
    }

    setLoading(true);
    setLoadingStep('Retrieving persisted vision analysis & running RAG reasoning...');
    try {
      const res = await api.queryAgent(
        q,
        selectedAssetId,
        selectedComponentId,
        selectedInspectionId
      );
      setAgentResponse(res);
      setDisplayMode('overlay');
    } catch (err: any) {
      alert(`Copilot workflow failed: ${err.message}`);
    } finally {
      setLoading(false);
      setLoadingStep('');
    }
  };

  const handleExecute = (promptOverride?: string) => {
    if (mode === 'upload') {
      handleRunUploadAndAnalyze(promptOverride);
    } else {
      handleRunExistingInspection(promptOverride);
    }
  };

  const sampleWorkflows = [
    {
      title: 'Upload & Classify Crack with CWC Repair Guidelines',
      q: 'Classify this concrete surface, locate the crack, and retrieve CWC statutory repair guidelines for the observed width.',
    },
    {
      title: 'Spillway Monolith Distress & Severity Audit',
      q: 'Analyze Spillway Section concrete surface and evaluate if detected distress exceeds critical CWC safety thresholds.',
    },
    {
      title: 'Longitudinal Comparison & Crackmeter Monitoring',
      q: 'Compare with baseline inspection and retrieve instrumentation recommendations for dynamic crack monitoring.',
    },
  ];

  const getToolIcon = (name: string) => {
    switch (name) {
      case 'classify_image':
        return Eye;
      case 'detect_defects':
        return ShieldAlert;
      case 'segment_defect':
        return Layers;
      case 'measure_defect':
        return Ruler;
      case 'compare_inspections':
        return Activity;
      case 'search_guidelines':
        return BookOpen;
      case 'generate_report':
        return FileText;
      default:
        return CheckCircle2;
    }
  };

  const primaryEvidence = agentResponse?.structured_response?.evidence_media?.[0];
  const classification = primaryEvidence?.classification;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold text-slate-900 tracking-tight flex items-center space-x-2">
          <Bot className="w-6 h-6 text-sky-600" />
          <span>Agentic Inspection Copilot & Multi-Stage RAG Pipeline</span>
        </h2>
        <p className="text-xs text-slate-500 mt-1">
          Upload concrete dam imagery to automatically execute: <strong>Classification</strong> (MobileNetV3) → <strong>Detection</strong> (FPN) → <strong>Segmentation</strong> (HybridCrackTrNet) → <strong>Quantification</strong> → <strong>CWC & DRIP Domain-Grounded RAG Guidance</strong>.
        </p>
      </div>

      {/* Mode Switcher & Configuration Box */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
        {/* Mode Toggle Pills */}
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-xs">
            <button
              onClick={() => setMode('upload')}
              className={`px-3.5 py-1.5 rounded-md font-semibold transition flex items-center space-x-1.5 ${
                mode === 'upload' ? 'bg-white shadow-sm text-sky-700' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Upload New Inspection Image</span>
            </button>
            <button
              onClick={() => setMode('select')}
              className={`px-3.5 py-1.5 rounded-md font-semibold transition flex items-center space-x-1.5 ${
                mode === 'select' ? 'bg-white shadow-sm text-sky-700' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Query Existing Inspection</span>
            </button>
          </div>

          <div className="text-[11px] font-medium text-slate-500">
            Pipeline: <span className="font-semibold text-sky-600">Classification → Detection → Segmentation → RAG</span>
          </div>
        </div>

        {assetsError && (
          <p role="alert" className="text-xs text-rose-600">
            Could not load dam assets: {assetsError}
          </p>
        )}
        {!assetsLoading && !assetsError && assets.length === 0 && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            <span>No dam assets are registered yet. Register an asset and at least one component to enable these selections.</span>
            <button
              type="button"
              onClick={onNavigateToAssets}
              className="rounded-md bg-amber-700 px-3 py-1.5 font-semibold text-white hover:bg-amber-800"
            >
              Register dam and component
            </button>
          </div>
        )}
        {selectedAssetId && !componentsLoading && !componentsError && components.length === 0 && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            <span>No components are registered for this dam yet.</span>
            <button
              type="button"
              onClick={onNavigateToAssets}
              className="rounded-md bg-amber-700 px-3 py-1.5 font-semibold text-white hover:bg-amber-800"
            >
              Add a component
            </button>
          </div>
        )}

        {/* Upload Mode UI */}
        {mode === 'upload' ? (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            {/* Upload Zone */}
            <div className="md:col-span-2 space-y-2">
              <label className="block font-semibold text-slate-800">
                Concrete Surface Image (Crack / Spalling Drone or Patrol Photo)
              </label>
              <div className="border-2 border-dashed border-slate-300 rounded-xl p-4 text-center hover:border-sky-500 transition cursor-pointer relative bg-slate-50/60 flex items-center justify-center min-h-[140px]">
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="absolute inset-0 opacity-0 cursor-pointer w-full h-full"
                />
                {previewUrl ? (
                  <div className="flex items-center space-x-4">
                    <img
                      src={previewUrl}
                      alt="Upload Preview"
                      className="h-28 w-28 object-cover rounded-lg border border-slate-200 shadow-sm"
                    />
                    <div className="text-left space-y-1">
                      <p className="font-bold text-slate-900">{file?.name}</p>
                      <p className="text-[11px] text-slate-500">
                        Size: {file ? (file.size / 1024).toFixed(1) : 0} KB
                      </p>
                      <span className="inline-block px-2 py-0.5 rounded text-[10px] font-semibold bg-sky-100 text-sky-800">
                        Ready for Classification & Segmentation
                      </span>
                      <p className="text-[10px] text-slate-400">Click or drag another image to replace</p>
                    </div>
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    <Upload className="w-8 h-8 text-sky-500 mx-auto" />
                    <p className="font-semibold text-slate-700">Click to select or drag and drop image here</p>
                    <p className="text-[11px] text-slate-400">Supports JPEG, PNG from mobile or UAV cameras</p>
                  </div>
                )}
              </div>
            </div>

            {/* Target Asset & Calibration Parameters */}
            <div className="space-y-3 bg-slate-50 p-3.5 rounded-xl border border-slate-200">
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Target Dam Asset</label>
                <select
                  value={selectedAssetId ?? ''}
                  onChange={(e) => setSelectedAssetId(e.target.value ? Number(e.target.value) : undefined)}
                  disabled={assetsLoading || assets.length === 0}
                  className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white text-xs"
                >
                  <option value="" disabled>
                    {assetsLoading ? 'Loading dam assets…' : assetsError ? 'Could not load dam assets' : assets.length ? 'Select a dam asset' : 'No dam assets registered'}
                  </option>
                  {assets.map((a) => (
                    <option key={a.id} value={a.id}>{a.name}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block font-semibold text-slate-700 mb-1">Component / Monolith</label>
                <select
                  value={selectedComponentId ?? ''}
                  onChange={(e) => setSelectedComponentId(e.target.value ? Number(e.target.value) : undefined)}
                  disabled={componentsLoading || !selectedAssetId || components.length === 0}
                  className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white text-xs"
                >
                  <option value="" disabled>
                    {!selectedAssetId ? 'Select a dam first' : componentsLoading ? 'Loading components…' : componentsError ? 'Could not load components' : components.length ? 'Select a component' : 'No components registered'}
                  </option>
                  {components.map((c) => (
                    <option key={c.id} value={c.id}>{c.name} ({c.identifier_code})</option>
                  ))}
                </select>
                {componentsError && <p className="mt-1 text-[10px] text-rose-600">{componentsError}</p>}
              </div>

              <div>
                <label className="block font-semibold text-slate-700 mb-1">Geometric Scale Factor (mm/pixel)</label>
                <input
                  type="number"
                  step="0.01"
                  value={scaleMmPerPixel}
                  onChange={(e) => setScaleMmPerPixel(parseFloat(e.target.value))}
                  className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white text-xs"
                  placeholder="0.45"
                />
                <span className="text-[10px] text-slate-400 block mt-0.5">Converts pixels to metric mm aperture</span>
              </div>
            </div>
          </div>
        ) : (
          /* Select Existing Inspection Mode UI */
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div>
              <label className="block font-semibold text-slate-700 mb-1">Dam Asset</label>
              <select
                value={selectedAssetId ?? ''}
                onChange={(e) => setSelectedAssetId(e.target.value ? Number(e.target.value) : undefined)}
                disabled={assetsLoading || assets.length === 0}
                className="w-full px-2.5 py-2 border border-slate-300 rounded-lg bg-white text-xs"
              >
                <option value="" disabled>
                  {assetsLoading ? 'Loading dam assets…' : assetsError ? 'Could not load dam assets' : assets.length ? 'Select a dam asset' : 'No dam assets registered'}
                </option>
                {assets.map((a) => (
                  <option key={a.id} value={a.id}>{a.name}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="block font-semibold text-slate-700 mb-1">Component</label>
              <select
                value={selectedComponentId ?? ''}
                onChange={(e) => setSelectedComponentId(e.target.value ? Number(e.target.value) : undefined)}
                disabled={componentsLoading || !selectedAssetId || components.length === 0}
                className="w-full px-2.5 py-2 border border-slate-300 rounded-lg bg-white text-xs"
              >
                <option value="" disabled>
                  {!selectedAssetId ? 'Select a dam first' : componentsLoading ? 'Loading components…' : componentsError ? 'Could not load components' : components.length ? 'Select a component' : 'No components registered'}
                </option>
                {components.map((c) => (
                  <option key={c.id} value={c.id}>{c.name}</option>
                ))}
              </select>
              {componentsError && <p role="alert" className="mt-1 text-[10px] text-rose-600">{componentsError}</p>}
            </div>
            <div>
              <label className="block font-semibold text-slate-700 mb-1">Inspection Record</label>
              <select
                value={selectedInspectionId ?? ''}
                onChange={(e) => setSelectedInspectionId(e.target.value ? Number(e.target.value) : undefined)}
                disabled={inspections.length === 0}
                className="w-full px-2.5 py-2 border border-slate-300 rounded-lg bg-white text-xs"
              >
                <option value="" disabled>
                  {inspectionsError ? 'Could not load inspections' : inspections.length ? 'Select an inspection' : 'No inspections recorded'}
                </option>
                {inspections.map((i) => (
                  <option key={i.id} value={i.id}>
                    Inspection #{i.id} ({i.inspection_date} - {i.inspection_cycle})
                  </option>
                ))}
              </select>
              {inspectionsError && <p role="alert" className="mt-1 text-[10px] text-rose-600">{inspectionsError}</p>}
            </div>
          </div>
        )}

        {/* Workflow Presets */}
        <div>
          <p className="text-xs font-semibold text-slate-700 mb-2">Preset Autonomous Engineering Workflows:</p>
          <div className="flex flex-wrap gap-2">
            {sampleWorkflows.map((item, idx) => (
              <button
                key={idx}
                onClick={() => {
                  setQuery(item.q);
                  handleExecute(item.q);
                }}
                className="px-3 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-sky-50 hover:border-sky-300 text-xs font-medium text-slate-700 transition flex items-center space-x-1.5"
              >
                <Sparkles className="w-3.5 h-3.5 text-sky-600" />
                <span>{item.title}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Query Input Bar & Execution Action */}
        <div className="flex items-center space-x-2 pt-1">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleExecute()}
            placeholder={
              mode === 'upload'
                ? "Optional instruction: e.g. 'Classify crack, measure aperture, and retrieve CWC repair guidelines'..."
                : "Instruct the copilot: e.g. 'Analyze Spillway Section 2 and explain why it was flagged'..."
            }
            className="flex-1 px-3.5 py-2.5 border border-slate-300 rounded-lg text-xs focus:outline-none focus:ring-1 focus:ring-sky-500"
          />
          <button
            onClick={() => handleExecute()}
            disabled={loading || (mode === 'upload' && !file)}
            className={`px-5 py-2.5 rounded-lg text-xs font-semibold text-white shadow-sm transition flex items-center space-x-1.5 ${
              loading || (mode === 'upload' && !file)
                ? 'bg-slate-400 cursor-not-allowed'
                : 'bg-slate-900 hover:bg-slate-800'
            }`}
          >
            {loading ? (
              <div className="flex items-center space-x-1.5">
                <RefreshCw className="w-4 h-4 animate-spin text-white" />
                <span>Analyzing Evidence...</span>
              </div>
            ) : (
              <>
                <span>{mode === 'upload' ? 'Upload & Run AI Copilot' : 'Execute Workflow'}</span>
                <ArrowRight className="w-4 h-4" />
              </>
            )}
          </button>
        </div>

        {/* Live Loading Step Indicator */}
        {loading && (
          <div className="p-3 bg-sky-50 border border-sky-200 rounded-lg flex items-center space-x-3 text-xs text-sky-900">
            <RefreshCw className="w-4 h-4 text-sky-600 animate-spin flex-shrink-0" />
            <span className="font-semibold">{loadingStep || 'Executing multi-stage evidence pipeline...'}</span>
          </div>
        )}
      </div>

      {/* Main Execution View: Tool Audit Trail + Synthesized Response + Visual Evidence */}
      {agentResponse && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left Column: Tool Audit Trail */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4 lg:col-span-1">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider flex items-center space-x-1.5">
                <Clock className="w-4 h-4 text-sky-600" />
                <span>Deterministic Tool Audit Trail</span>
              </h3>
              <span className="text-[11px] font-mono text-slate-400">
                {agentResponse.execution_time_seconds}s
              </span>
            </div>

            <div className="space-y-3">
              {agentResponse.audit_trail.map((tool, idx) => {
                const Icon = getToolIcon(tool.tool_name);
                return (
                  <div key={idx} className="p-3 rounded-lg border border-slate-200 bg-slate-50/60 space-y-1.5 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-bold text-sky-700 flex items-center space-x-1.5">
                        <Icon className="w-3.5 h-3.5" />
                        <span>{tool.tool_name}()</span>
                      </span>
                      <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-emerald-100 text-emerald-800">
                        {tool.status}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-600 leading-tight">
                      {tool.output_summary}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right Column: Structured Evidence Synthesis & Visual Evidence */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-6 lg:col-span-2 space-y-6">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  Multi-Stage AI Evidence & Grounded Decision Support
                </h3>
                <p className="text-xs text-slate-500">
                  Component: {agentResponse.structured_response.component_analyzed}
                  {agentResponse.structured_response.inspection_id && (
                    <span> • Inspection #{agentResponse.structured_response.inspection_id}</span>
                  )}
                </p>
              </div>

              {agentResponse.structured_response.inspection_id && (
                <button
                  onClick={() => onNavigateToReport(agentResponse.structured_response.inspection_id!)}
                  className="px-3.5 py-2 bg-sky-600 hover:bg-sky-700 text-white font-semibold rounded-lg text-xs shadow-sm transition flex items-center space-x-1.5"
                >
                  <FileText className="w-3.5 h-3.5" />
                  <span>Compile PDF Inspection Report</span>
                </button>
              )}
            </div>

            {/* Visual Evidence Section: Classification -> Detection -> Segmentation */}
            {primaryEvidence && (
              <div className="p-4 bg-slate-50 rounded-xl border border-slate-200 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-200 pb-2">
                  <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                    <Eye className="w-4 h-4 text-sky-600" />
                    <span>Independent Classification, Localization & Segmentation</span>
                  </h4>

                  <div className="inline-flex rounded-lg border border-slate-300 p-0.5 bg-white text-xs">
                    <button
                      onClick={() => setDisplayMode('overlay')}
                      className={`px-2.5 py-1 rounded font-medium transition ${
                        displayMode === 'overlay' ? 'bg-sky-600 text-white font-semibold' : 'text-slate-600'
                      }`}
                    >
                      Defect Localization
                    </button>
                    <button
                      onClick={() => setDisplayMode('mask')}
                      className={`px-2.5 py-1 rounded font-medium transition ${
                        displayMode === 'mask' ? 'bg-sky-600 text-white font-semibold' : 'text-slate-600'
                      }`}
                    >
                      Segmentation Mask
                    </button>
                    <button
                      onClick={() => setDisplayMode('original')}
                      className={`px-2.5 py-1 rounded font-medium transition ${
                        displayMode === 'original' ? 'bg-sky-600 text-white font-semibold' : 'text-slate-600'
                      }`}
                    >
                      Original Surface
                    </button>
                  </div>
                </div>

                {/* Viewport for image */}
                <div className="relative bg-slate-950 rounded-xl overflow-hidden flex items-center justify-center max-h-[380px] border border-slate-800">
                  {displayMode === 'overlay' && primaryEvidence.segmentation_result?.localization_overlay_path && (
                    <img
                      src={`/${primaryEvidence.segmentation_result.localization_overlay_path}`}
                      alt="Generic defect localization boxes"
                      className="object-contain max-h-[380px] w-full"
                    />
                  )}
                  {displayMode === 'mask' && primaryEvidence.segmentation_result?.mask_path && (
                    <img
                      src={`/${primaryEvidence.segmentation_result.mask_path}`}
                      alt="Defect Segmentation Mask"
                      className="object-contain max-h-[380px] w-full bg-black"
                    />
                  )}
                  {(displayMode === 'original' || (displayMode === 'overlay' && !primaryEvidence.segmentation_result?.localization_overlay_path) || (displayMode === 'mask' && !primaryEvidence.segmentation_result?.mask_path)) && primaryEvidence.file_path && (
                    <img
                      src={`/${primaryEvidence.file_path}`}
                      alt="Concrete Surface"
                      className="object-contain max-h-[380px] w-full"
                    />
                  )}
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                  <div className="bg-white p-3 rounded-lg border border-slate-200 space-y-2">
                    <p className="font-bold text-slate-800">Classification Results</p>
                    {(primaryEvidence.classifications ?? []).map((prediction) => (
                      <p key={prediction.model_id} className="text-slate-700">
                        {prediction.model_name}: <strong>{prediction.predicted_class}</strong> · {(prediction.confidence * 100).toFixed(1)}%
                      </p>
                    ))}
                    {!(primaryEvidence.classifications?.length) && classification && (
                      <p className="text-slate-700">{classification.classifier_model}: crack probability {(classification.crack_probability * 100).toFixed(1)}%</p>
                    )}
                  </div>
                  <div className="bg-white p-3 rounded-lg border border-slate-200 space-y-2">
                    <p className="font-bold text-slate-800">Defect Localization</p>
                    <p>{primaryEvidence.defects.length} generic DEFECT box(es)</p>
                    {primaryEvidence.defects.map((detection) => (
                      <p key={detection.id} className="text-slate-700">
                        {detection.defect_class} · {(detection.confidence * 100).toFixed(1)}% · normalized [{detection.bbox.map((value) => value.toFixed(3)).join(', ')}]
                      </p>
                    ))}
                  </div>
                  <div className="bg-white p-3 rounded-lg border border-slate-200 space-y-2">
                    <p className="font-bold text-slate-800">Segmentation Results</p>
                    {primaryEvidence.segmentation_result ? (
                      <>
                        <p>{primaryEvidence.segmentation_result.model_name}</p>
                        <p className="text-red-600">Crack {primaryEvidence.segmentation_result.defect_percentages.crack}%</p>
                        <p className="text-blue-600">Spalling {primaryEvidence.segmentation_result.defect_percentages.spalling}%</p>
                        <p className="text-slate-600">Total {primaryEvidence.segmentation_result.defect_percentages.total_defect}% of image pixels</p>
                      </>
                    ) : <p>No image-level segmentation result is available.</p>}
                  </div>
                </div>
              </div>
            )}

            {/* 1. Multi-Stage Visual Observations */}
            <div className="space-y-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                <ShieldAlert className="w-4 h-4 text-rose-600" />
                <span>1. Multi-Stage AI Visual Observations</span>
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-700 list-disc list-inside bg-slate-50 p-3 rounded-lg border border-slate-100">
                {agentResponse.structured_response.visual_observations.map((obs, idx) => (
                  <li key={idx} className="leading-relaxed">{obs}</li>
                ))}
              </ul>
            </div>

            {/* 2. Historical & Longitudinal Evidence */}
            <div className="space-y-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                <Activity className="w-4 h-4 text-emerald-600" />
                <span>2. Historical & Longitudinal Change Evidence</span>
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-700 list-disc list-inside bg-slate-50 p-3 rounded-lg border border-slate-100">
                {agentResponse.structured_response.historical_evidence.map((hist, idx) => (
                  <li key={idx} className="leading-relaxed">{hist}</li>
                ))}
              </ul>
            </div>

            {/* 3. Authoritative CWC & DRIP Regulatory Guidance */}
            <div className="space-y-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                <BookOpen className="w-4 h-4 text-indigo-600" />
                <span>3. Authoritative CWC & DRIP Technical Guidance (RAG Grounded)</span>
              </h4>
              <div className="space-y-2">
                {agentResponse.structured_response.regulatory_guidance.map((guid, idx) => (
                  <div key={idx} className="p-3 bg-indigo-50/50 rounded-lg border border-indigo-100 text-xs text-indigo-950 leading-relaxed">
                    {guid}
                  </div>
                ))}
              </div>

              {/* Citations list */}
              {agentResponse.structured_response.citations.length > 0 && (
                <div className="pt-1">
                  <p className="text-[11px] font-semibold text-slate-600 mb-1">Preserved Statutory Citations:</p>
                  <div className="flex flex-wrap gap-1.5">
                    {agentResponse.structured_response.citations.map((c, idx) => (
                      <span key={idx} className="text-[10px] font-mono bg-slate-100 text-slate-700 px-2 py-0.5 rounded border border-slate-200">
                        {c}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* 4. Suggested Actionable Follow-Up */}
            <div className="space-y-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                <CheckCircle2 className="w-4 h-4 text-amber-600" />
                <span>4. Suggested Engineering Follow-Up (Human Verification Required)</span>
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-700 list-decimal list-inside bg-amber-50/40 p-3 rounded-lg border border-amber-100">
                {agentResponse.structured_response.suggested_actions.map((act, idx) => (
                  <li key={idx} className="leading-relaxed">{act}</li>
                ))}
              </ul>
            </div>

            {/* 5. Statutory Safety Boundary Disclaimer */}
            <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 flex items-start space-x-2">
              <AlertTriangle className="w-4 h-4 text-rose-600 flex-shrink-0 mt-0.5" />
              <p className="leading-relaxed font-medium">
                {agentResponse.structured_response.statutory_safety_disclaimer}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
