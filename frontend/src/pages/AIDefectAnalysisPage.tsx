import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import {
  Asset, Component, DetectionModel, DetectionPrediction, Inspection, SegmentationModel, SegmentationPrediction
} from '../types';
import {
  Upload, ShieldAlert,
  Sliders, Ruler, RefreshCw, FileText, Check, ArrowRight
} from 'lucide-react';

interface AIDefectAnalysisPageProps {
  initialAssetId?: number;
  initialComponentId?: number;
  onNavigateToReport: (inspectionId: number) => void;
  onNavigateToCopilot?: (inspectionId: number) => void;
  onNavigateToAssets: () => void;
}

export const AIDefectAnalysisPage: React.FC<AIDefectAnalysisPageProps> = ({
  initialAssetId,
  initialComponentId,
  onNavigateToReport,
  onNavigateToCopilot,
  onNavigateToAssets,
}) => {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [assetsLoading, setAssetsLoading] = useState(true);
  const [assetsError, setAssetsError] = useState<string | null>(null);
  const [selectedAssetId, setSelectedAssetId] = useState<number | undefined>(initialAssetId);
  const [selectedComponentId, setSelectedComponentId] = useState<number | undefined>(initialComponentId);
  const [components, setComponents] = useState<Component[]>([]);
  const [componentsLoading, setComponentsLoading] = useState(false);
  const [componentsError, setComponentsError] = useState<string | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [scaleMmPerPixel, setScaleMmPerPixel] = useState<number | undefined>(0.45);
  const [isCalibrated, setIsCalibrated] = useState(true);
  const [inspectionCycle, setInspectionCycle] = useState('Pre-Monsoon');
  const [notes, setNotes] = useState('');

  const [loading, setLoading] = useState(false);
  const [currentInspection, setCurrentInspection] = useState<Inspection | null>(null);
  const [segmentationModels, setSegmentationModels] = useState<SegmentationModel[]>([]);
  const [selectedSegmentationModel, setSelectedSegmentationModel] = useState('hybrid_cracktrnet');
  const [detectionModels, setDetectionModels] = useState<DetectionModel[]>([]);
  const [selectedDetectionModel, setSelectedDetectionModel] = useState('yolov8s_baseline');
  const [detectionModelsError, setDetectionModelsError] = useState<string | null>(null);
  const [segmentationResult, setSegmentationResult] = useState<SegmentationPrediction | null>(null);
  const [comparisonResults, setComparisonResults] = useState<SegmentationPrediction[]>([]);
  const [segmentationLoading, setSegmentationLoading] = useState(false);
  const [detectionResult, setDetectionResult] = useState<DetectionPrediction | null>(null);
  const [detectionLoading, setDetectionLoading] = useState(false);

  // Studio Display Mode: 'overlay' | 'original' | 'mask'
  const [displayMode, setDisplayMode] = useState<'overlay' | 'original' | 'mask'>('overlay');

  // Inspector Verification form state
  const [isVerified, setIsVerified] = useState(false);
  const [inspectorNotes, setInspectorNotes] = useState('');
  const [verifiedSuccess, setVerifiedSuccess] = useState(false);

  useEffect(() => {
    let active = true;
    api.getAssets().then((data) => {
      if (!active) return;
      setAssets(data);
      if (data.length === 0) {
        setSelectedAssetId(undefined);
      } else if (!data.some((asset) => asset.id === selectedAssetId)) {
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
    api.getSegmentationModels()
      .then(({ models }) => {
        setSegmentationModels(models);
        const firstAvailable = models.find((model) => model.available);
        if (firstAvailable && !models.some((model) => model.id === selectedSegmentationModel && model.available)) {
          setSelectedSegmentationModel(firstAvailable.id);
        }
      })
      .catch(() => setSegmentationModels([]));
  }, []);

  useEffect(() => {
    api.getDetectionModels()
      .then(({ models, default_model_id }) => {
        setDetectionModels(models);
        const firstAvailable = models.find((model) => model.available);
        if (firstAvailable && !models.some((model) => model.id === selectedDetectionModel && model.available)) {
          setSelectedDetectionModel(
            models.some((model) => model.id === default_model_id && model.available)
              ? default_model_id
              : firstAvailable.id,
          );
        }
      })
      .catch((err) => setDetectionModelsError(err instanceof Error ? err.message : 'Failed to load detection models.'));
  }, []);

  useEffect(() => {
    let active = true;
    setComponents([]);
    setSelectedComponentId(undefined);
    setComponentsError(null);
    setComponentsLoading(Boolean(selectedAssetId));
    if (!selectedAssetId) return () => { active = false; };

    api.getComponents(selectedAssetId).then((comps) => {
      if (!active) return;
      setComponents(comps);
      if (comps.length > 0) {
        const preferredComponent = comps.find((component) => component.id === initialComponentId);
        setSelectedComponentId(preferredComponent?.id ?? comps[0].id);
      }
    }).catch((err) => {
      console.error('Failed to load components', err);
      if (active) setComponentsError(err instanceof Error ? err.message : 'Failed to load components.');
    }).finally(() => {
      if (active) setComponentsLoading(false);
    });
    return () => { active = false; };
  }, [selectedAssetId]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selected = e.target.files[0];
      setFile(selected);
      setCurrentInspection(null);
      setSegmentationResult(null);
      setComparisonResults([]);
      setDetectionResult(null);
    }
  };

  const handleRunInspection = async () => {
    if (!file || !selectedAssetId || !selectedComponentId) {
      alert('Please select a dam asset, component, and an inspection image.');
      return;
    }

    setLoading(true);
    setVerifiedSuccess(false);

    try {
      const formData = new FormData();
      formData.append('asset_id', selectedAssetId.toString());
      formData.append('component_id', selectedComponentId.toString());
      formData.append('inspection_cycle', inspectionCycle);
      formData.append('notes', notes);
      formData.append('detection_model_id', selectedDetectionModel);
      if (isCalibrated && scaleMmPerPixel) {
        formData.append('scale_mm_per_pixel', scaleMmPerPixel.toString());
      }
      formData.append('file', file);

      const inspection = await api.uploadInspection(formData);
      setCurrentInspection(inspection);
      const savedSegmentation = inspection.images?.[0]?.segmentation_result;
      setSegmentationResult(savedSegmentation ? {
        model_id: savedSegmentation.model_id,
        model_name: savedSegmentation.model_name,
        mask_url: `/${savedSegmentation.mask_path}`,
        overlay_url: `/${savedSegmentation.overlay_path}`,
        defect_percentages: savedSegmentation.defect_percentages,
        class_pixel_counts: savedSegmentation.class_pixel_counts,
        inference_time_ms: savedSegmentation.inference_time_ms,
        image_size: savedSegmentation.image_size,
      } : null);
      setDisplayMode('overlay');
    } catch (err: any) {
      alert(`AI Inspection failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleSegmentation = async (compareAll = false) => {
    if (!file) {
      alert('Select an inspection image before running segmentation.');
      return;
    }
    setSegmentationLoading(true);
    try {
      if (compareAll) {
        const response = await api.compareSegmentation(file);
        setComparisonResults(response.results);
        setSegmentationResult(response.results.find((result) => result.model_id === selectedSegmentationModel) ?? response.results[0] ?? null);
      } else {
        setSegmentationResult(await api.predictSegmentation(file, selectedSegmentationModel));
        setComparisonResults([]);
      }
    } catch (err: any) {
      alert(`Segmentation failed: ${err.message}`);
    } finally {
      setSegmentationLoading(false);
    }
  };

  const handleDetection = async () => {
    if (!file) {
      alert('Select an inspection image before running detection.');
      return;
    }
    setDetectionLoading(true);
    try {
      setDetectionResult(await api.detectDefects(file, selectedDetectionModel));
    } catch (err: any) {
      alert(`YOLO detection failed: ${err.message}`);
    } finally {
      setDetectionLoading(false);
    }
  };

  const handleSaveVerification = async () => {
    if (!currentInspection || !currentInspection.images?.[0]?.defects?.[0]) return;
    const defectId = currentInspection.images[0].defects[0].id;
    try {
      await api.verifyDefect(currentInspection.id, defectId, isVerified, inspectorNotes);
      setVerifiedSuccess(true);
      setTimeout(() => setVerifiedSuccess(false), 3000);
    } catch (err: any) {
      alert(`Verification failed: ${err.message}`);
    }
  };

  const activeImage = currentInspection?.images?.[0];
  const classificationResults = activeImage?.classifications ?? [];
  const detections = activeImage?.defects ?? [];
  const savedSegmentation = activeImage?.segmentation_result;
  const localizationOverlayPath = activeImage?.file_path
    ? `/${activeImage.file_path.replace(/\.[^/.]+$/, '_localization.jpg')}`
    : undefined;
  const segmentationMeasurements = savedSegmentation && segmentationResult?.model_id === savedSegmentation.model_id
    ? savedSegmentation.measurements
    : undefined;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold text-slate-900 tracking-tight">AI Defect Analysis & Verification Studio</h2>
        <p className="text-xs text-slate-500 mt-1">
          Upload concrete dam inspection imagery to run the multi-stage vision pipeline (Classification, Detection, Segmentation & Metric Measurement).
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Upload & Configuration Controls */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4 lg:col-span-1">
          <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5 border-b border-slate-100 pb-2">
            <Sliders className="w-4 h-4 text-sky-600" />
            <span>Inspection Parameters</span>
          </h3>

          <div className="space-y-3 text-xs">
            <div>
              <label className="block font-medium text-slate-700 mb-1">Target Dam Asset</label>
              <select
                value={selectedAssetId ?? ''}
                onChange={(e) => setSelectedAssetId(e.target.value ? Number(e.target.value) : undefined)}
                disabled={assetsLoading || assets.length === 0}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
              >
                <option value="" disabled>
                  {assetsLoading ? 'Loading dam assets…' : assetsError ? 'Could not load dam assets' : assets.length ? 'Select a dam asset' : 'No dam assets registered'}
                </option>
                {assets.map((a) => (
                  <option key={a.id} value={a.id}>{a.name}</option>
                ))}
              </select>
              {assetsError && <p role="alert" className="text-[11px] text-rose-600 mt-1">{assetsError}</p>}
              {!assetsLoading && !assetsError && assets.length === 0 && (
                <div className="mt-2 text-[11px] text-amber-700">
                  <p>No dams registered yet. Register an asset and component before starting an inspection.</p>
                  <button type="button" onClick={onNavigateToAssets} className="mt-1 font-semibold underline">
                    Register dam and component
                  </button>
                </div>
              )}
            </div>

            <div className="p-3 bg-sky-50 border border-sky-100 rounded-lg space-y-2">
              <label className="block font-semibold text-slate-800">Trained Segmentation Model</label>
              <select
                value={selectedSegmentationModel}
                onChange={(e) => setSelectedSegmentationModel(e.target.value)}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded bg-white text-xs"
              >
                {segmentationModels.filter((model) => model.available).map((model) => (
                  <option key={model.id} value={model.id}>{model.name}</option>
                ))}
              </select>
              <p className="text-[10px] text-slate-500">Classes: black background, red crack, blue spalling.</p>
              <div className="grid grid-cols-2 gap-2">
                <button onClick={() => handleSegmentation(false)} disabled={segmentationLoading || !file}
                  className="py-2 rounded bg-slate-800 hover:bg-slate-900 disabled:bg-slate-400 text-white text-xs font-semibold">
                  {segmentationLoading ? 'Running...' : 'Run Segmentation'}
                </button>
                <button onClick={() => handleSegmentation(true)} disabled={segmentationLoading || !file}
                  className="py-2 rounded border border-sky-600 text-sky-700 hover:bg-sky-100 disabled:text-slate-400 text-xs font-semibold">
                  Compare All 5
                </button>
              </div>
              <label htmlFor="detection-model" className="block font-semibold text-slate-800">Bounding-Box Detection Model</label>
              <select
                id="detection-model"
                value={selectedDetectionModel}
                onChange={(event) => setSelectedDetectionModel(event.target.value)}
                disabled={!detectionModels.some((model) => model.available)}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded bg-white text-xs"
              >
                {detectionModels.map((model) => (
                  <option key={model.id} value={model.id} disabled={!model.available}>
                    {model.name} · {model.available ? model.checkpoint : 'checkpoint unavailable'}
                  </option>
                ))}
              </select>
              {detectionModelsError && <p role="alert" className="text-[10px] text-rose-600">{detectionModelsError}</p>}
              <button onClick={handleDetection} disabled={detectionLoading || !file || !detectionModels.some((model) => model.available)}
                className="w-full py-2 rounded bg-sky-700 hover:bg-sky-800 disabled:bg-slate-400 text-white text-xs font-semibold">
                {detectionLoading ? 'Detecting Defects...' : `Run ${detectionModels.find((model) => model.id === selectedDetectionModel)?.name ?? 'YOLO'} Detection`}
              </button>
              <p className="text-[10px] text-slate-500">Detection locates crack and spalling regions; segmentation separately measures defect pixels.</p>
            </div>

            <div>
              <label className="block font-medium text-slate-700 mb-1">Component / Monolith</label>
              <select
                value={selectedComponentId ?? ''}
                onChange={(e) => setSelectedComponentId(e.target.value ? Number(e.target.value) : undefined)}
                disabled={componentsLoading || !selectedAssetId || components.length === 0}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
              >
                <option value="" disabled>
                  {!selectedAssetId ? 'Select a dam first' : componentsLoading ? 'Loading components…' : componentsError ? 'Could not load components' : components.length ? 'Select a component' : 'No components registered'}
                </option>
                {components.map((c) => (
                  <option key={c.id} value={c.id}>{c.name} ({c.identifier_code})</option>
                ))}
              </select>
              {componentsError && <p role="alert" className="text-[11px] text-rose-600 mt-1">{componentsError}</p>}
              {selectedAssetId && !componentsLoading && !componentsError && components.length === 0 && (
                <div className="mt-1 text-[11px] text-amber-700">
                  <p>No components are registered for this dam.</p>
                  <button type="button" onClick={onNavigateToAssets} className="mt-1 font-semibold underline">
                    Add a component
                  </button>
                </div>
              )}
            </div>

            <div>
              <label className="block font-medium text-slate-700 mb-1">Inspection Cycle</label>
              <select
                value={inspectionCycle}
                onChange={(e) => setInspectionCycle(e.target.value)}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
              >
                <option>Pre-Monsoon</option>
                <option>Post-Monsoon</option>
                <option>Special Flood Assessment</option>
              </select>
            </div>

            {/* Calibration Control */}
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-800 flex items-center space-x-1">
                  <Ruler className="w-3.5 h-3.5 text-sky-600" />
                  <span>Geometric Scale Calibration</span>
                </span>
                <input
                  type="checkbox"
                  checked={isCalibrated}
                  onChange={(e) => setIsCalibrated(e.target.checked)}
                  className="rounded text-sky-600"
                />
              </div>

              {isCalibrated ? (
                <div>
                  <label className="text-[11px] text-slate-500 block mb-1">Scale Factor (mm/pixel)</label>
                  <input
                    type="number"
                    step="0.0001"
                    value={scaleMmPerPixel}
                    onChange={(e) => setScaleMmPerPixel(parseFloat(e.target.value))}
                    className="w-full px-2.5 py-1.5 border border-slate-300 rounded bg-white text-xs"
                    placeholder="e.g. 0.4500"
                  />
                  <span className="text-[10px] text-slate-400 mt-0.5 block">
                    Converts pixel geometry to real millimeters & cm².
                  </span>
                </div>
              ) : (
                <span className="text-[11px] text-amber-700 font-medium block">
                  Uncalibrated mode: Dimensions will be reported in screen pixels.
                </span>
              )}
            </div>

            {/* Image Uploader */}
            <div>
              <label className="block font-medium text-slate-700 mb-1">Concrete Surface Image</label>
              <div className="border-2 border-dashed border-slate-300 rounded-lg p-4 text-center hover:border-sky-500 transition cursor-pointer relative bg-slate-50/50">
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="absolute inset-0 opacity-0 cursor-pointer"
                />
                <Upload className="w-6 h-6 text-slate-400 mx-auto mb-1.5" />
                <p className="text-xs font-medium text-slate-700">
                  {file ? file.name : 'Select or drop image file'}
                </p>
                <p className="text-[10px] text-slate-400 mt-0.5">JPEG or PNG from drone / mobile patrol</p>
              </div>
            </div>

            <button
              onClick={handleRunInspection}
              disabled={loading || !file}
              className={`w-full py-2.5 rounded-lg text-xs font-semibold text-white shadow-sm transition flex items-center justify-center space-x-2 ${
                loading || !file
                  ? 'bg-slate-400 cursor-not-allowed'
                  : 'bg-sky-600 hover:bg-sky-700'
              }`}
            >
              {loading ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Processing Multi-Stage Vision...</span>
                </>
              ) : (
                <>
                  <ShieldAlert className="w-4 h-4" />
                  <span>Execute AI Inspection</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Right Columns: Inspection Studio Canvas & Defect Geometry */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-6 lg:col-span-2 space-y-6">
          {currentInspection ? (
            <>
              {/* Studio Canvas Controls */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-3">
                <div className="flex items-center space-x-2">
                  <span className="text-xs font-bold text-slate-900">Inspection #{currentInspection.id}</span>
                  <span className="text-xs text-slate-500">• {currentInspection.asset_name} ({currentInspection.component_name})</span>
                </div>

                <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-xs">
                  <button
                    onClick={() => setDisplayMode('overlay')}
                    className={`px-3 py-1 rounded-md font-medium transition ${
                      displayMode === 'overlay' ? 'bg-white shadow-sm text-sky-700 font-semibold' : 'text-slate-600'
                    }`}
                  >
                    Segmentation Overlay
                  </button>
                  <button
                    onClick={() => setDisplayMode('mask')}
                    className={`px-3 py-1 rounded-md font-medium transition ${
                      displayMode === 'mask' ? 'bg-white shadow-sm text-sky-700 font-semibold' : 'text-slate-600'
                    }`}
                  >
                    Three-Class Segmentation Mask
                  </button>
                  <button
                    onClick={() => setDisplayMode('original')}
                    className={`px-3 py-1 rounded-md font-medium transition ${
                      displayMode === 'original' ? 'bg-white shadow-sm text-sky-700 font-semibold' : 'text-slate-600'
                    }`}
                  >
                    Original Photo
                  </button>
                </div>
              </div>

              {/* Image Viewport */}
              <div className="relative bg-slate-950 rounded-xl overflow-hidden flex items-center justify-center max-h-[440px] border border-slate-800">
                {displayMode === 'overlay' && segmentationResult?.overlay_url && (
                  <img
                    src={segmentationResult.overlay_url}
                    alt="Segmentation overlay"
                    className="object-contain max-h-[440px] w-full"
                  />
                )}
                {displayMode === 'mask' && segmentationResult?.mask_url && (
                  <img
                    src={segmentationResult.mask_url}
                    alt="Segmentation Mask"
                    className="object-contain max-h-[440px] w-full bg-black"
                  />
                )}
                {(displayMode === 'original' || (displayMode === 'overlay' && !segmentationResult?.overlay_url) || (displayMode === 'mask' && !segmentationResult?.mask_url)) && activeImage?.file_path && (
                  <img
                    src={`/${activeImage.file_path}`}
                    alt="Inspection Surface"
                    className="object-contain max-h-[440px] w-full"
                  />
                )}
              </div>

              <section className="space-y-3" aria-labelledby="classification-results">
                <div>
                  <h4 id="classification-results" className="text-xs font-bold text-slate-800 uppercase tracking-wider">Classification Results</h4>
                  <p className="text-[11px] text-slate-500 mt-1">Independent binary predictions from both classifiers. These do not gate localization or segmentation.</p>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {classificationResults.map((prediction) => (
                    <div key={prediction.model_id} className="p-3 rounded-lg border border-slate-200 bg-slate-50">
                      <p className="text-[10px] text-slate-500 font-medium">{prediction.model_name}</p>
                      <p className={`text-sm font-bold mt-0.5 ${prediction.predicted_class === 'CRACK' ? 'text-rose-700' : 'text-emerald-700'}`}>
                        {prediction.predicted_class} · {(prediction.confidence * 100).toFixed(1)}% confidence
                      </p>
                      <p className="text-[10px] text-slate-500 mt-1">
                        Crack {(prediction.crack_probability * 100).toFixed(1)}% · No crack {(prediction.no_crack_probability * 100).toFixed(1)}%
                      </p>
                    </div>
                  ))}
                  {classificationResults.length === 0 && <p className="text-xs text-slate-500">No classifier results are available.</p>}
                </div>
              </section>

              <section className="space-y-3" aria-labelledby="defect-localization">
                <div>
                  <h4 id="defect-localization" className="text-xs font-bold text-slate-800 uppercase tracking-wider">
                    {activeImage?.vision_analysis?.detector_model ?? 'YOLO Defect Detection'} · {detections.length} {detections.length === 1 ? 'defect' : 'defects'}
                  </h4>
                  <p className="text-[11px] text-slate-500 mt-1">Class-aware bounding boxes locate defects; this is separate from image-level crack classification and pixel segmentation.</p>
                </div>
                {localizationOverlayPath && (
                  <img
                    src={localizationOverlayPath}
                    alt="Generic defect bounding boxes"
                    className="rounded-lg border border-slate-200 w-full max-h-[360px] object-contain bg-slate-950"
                  />
                )}
                {detections.length > 0 ? (
                  <div className="space-y-2">
                    {detections.map((detection) => {
                      const width = activeImage?.width ?? 0;
                      const height = activeImage?.height ?? 0;
                      const coordinates = [
                        Math.round(detection.bbox_xmin * width),
                        Math.round(detection.bbox_ymin * height),
                        Math.round(detection.bbox_xmax * width),
                        Math.round(detection.bbox_ymax * height),
                      ];
                      return (
                        <div key={detection.id} className="flex flex-wrap justify-between gap-2 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs">
                          <span className="font-bold text-orange-700">{detection.defect_class} · {(detection.confidence * 100).toFixed(1)}% confidence</span>
                          <span className="text-slate-600">Pixels [x1, y1, x2, y2]: [{coordinates.join(', ')}]</span>
                          <span className="text-slate-500">Normalized: [{[detection.bbox_xmin, detection.bbox_ymin, detection.bbox_xmax, detection.bbox_ymax].map((value) => value.toFixed(3)).join(', ')}]</span>
                        </div>
                      );
                    })}
                    <div className="p-4 border border-slate-200 rounded-lg bg-slate-50/60 space-y-3 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-slate-800">Inspector Verification</span>
                        {verifiedSuccess && <span className="text-emerald-600 font-semibold flex items-center"><Check className="w-3.5 h-3.5 mr-1" /> Annotation verified</span>}
                      </div>
                      <div className="flex items-center space-x-2">
                        <input type="checkbox" id="verify-check" checked={isVerified} onChange={(e) => setIsVerified(e.target.checked)} className="rounded text-sky-600" />
                        <label htmlFor="verify-check" className="font-medium text-slate-700">I reviewed the detector's defect localization bounds.</label>
                      </div>
                      <input type="text" placeholder="Optional inspector notes..." value={inspectorNotes} onChange={(e) => setInspectorNotes(e.target.value)} className="w-full px-3 py-1.5 border border-slate-300 rounded bg-white" />
                      <button onClick={handleSaveVerification} className="px-3.5 py-1.5 bg-slate-900 hover:bg-slate-800 text-white font-medium rounded text-xs transition">Commit Verification</button>
                    </div>
                  </div>
                ) : <p className="text-xs text-slate-500">No defect regions met the detector confidence threshold.</p>}
              </section>

              <div className="flex flex-wrap justify-end gap-2">
                {onNavigateToCopilot && (
                  <button onClick={() => onNavigateToCopilot(currentInspection.id)} className="px-3 py-1.5 bg-slate-900 hover:bg-slate-800 text-white font-semibold rounded text-xs transition flex items-center space-x-1">
                    <ArrowRight className="w-3.5 h-3.5" /><span>Consult AI Copilot</span>
                  </button>
                )}
                <button onClick={() => onNavigateToReport(currentInspection.id)} className="px-3 py-1.5 bg-sky-600 hover:bg-sky-700 text-white font-semibold rounded text-xs transition flex items-center space-x-1">
                  <FileText className="w-3.5 h-3.5" /><span>Compile Report</span>
                </button>
              </div>
            </>
          ) : (
            <div className="py-24 text-center text-slate-400 space-y-2">
              <ShieldAlert className="w-12 h-12 mx-auto text-slate-300" />
              <p className="text-sm font-semibold text-slate-600">No Active Inspection Loaded</p>
              <p className="text-xs text-slate-400 max-w-sm mx-auto">
                Select parameters on the left and upload an inspection image to run real-time defect classification, detection, and segmentation.
              </p>
            </div>
          )}
        </div>
      </div>

      {detectionResult && (
        <section className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">
                {detectionResult.model_name} Detection Results
              </h3>
              <p className="text-xs text-slate-500">
                {detectionResult.detection_count} {detectionResult.detection_count === 1 ? 'defect' : 'defects'} detected · {detectionResult.inference_time_ms} ms
              </p>
            </div>
            <div className="flex gap-3 text-xs font-medium">
              <span className="text-orange-700">Crack · class {Object.keys(detectionResult.class_mapping).find((id) => detectionResult.class_mapping[id] === 'crack')}</span>
              <span className="text-sky-700">Spalling · class {Object.keys(detectionResult.class_mapping).find((id) => detectionResult.class_mapping[id] === 'spalling')}</span>
            </div>
          </div>
          <img
            src={detectionResult.annotated_image_url}
            alt={`${detectionResult.model_name} detections with class labels and confidence scores`}
            className="rounded-lg border border-slate-200 w-full max-h-[520px] object-contain bg-slate-950"
          />
          {detectionResult.detections.length > 0 ? (
            <div className="space-y-2">
              {detectionResult.detections.map((detection, index) => (
                <div key={`${detection.class_id}-${index}`} className="flex flex-wrap justify-between gap-2 p-3 rounded-lg border border-slate-200 bg-slate-50 text-xs">
                  <span className="font-bold text-slate-800 capitalize">
                    {detection.class_name} · {(detection.confidence * 100).toFixed(1)}% confidence
                  </span>
                  <span className="text-slate-600">
                    Pixels [x1, y1, x2, y2]: [{detection.bbox_pixels.join(', ')}]
                  </span>
                  <span className="text-slate-500">
                    Normalized: [{detection.bbox.map((value) => value.toFixed(3)).join(', ')}]
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">No defects met this model's confidence threshold.</p>
          )}
        </section>
      )}

      {segmentationResult && (
        <section className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Segmentation Results · {segmentationResult.model_name}</h3>
              <p className="text-xs text-slate-500">Independent three-class, full-image mask · inference time: {segmentationResult.inference_time_ms} ms</p>
            </div>
            <div className="flex gap-3 text-xs font-medium">
              <span className="text-red-600">Crack {segmentationResult.defect_percentages.crack}%</span>
              <span className="text-blue-600">Spalling {segmentationResult.defect_percentages.spalling}%</span>
              <span className="text-slate-700">Total {segmentationResult.defect_percentages.total_defect}%</span>
            </div>
          </div>
          {segmentationMeasurements && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                <p className="text-[10px] text-slate-500 font-medium">Whole-mask defect area</p>
                <p className="text-sm font-bold text-slate-900 mt-0.5">
                  {typeof segmentationMeasurements.metric_area_cm2 === 'number'
                    ? `${segmentationMeasurements.metric_area_cm2} cm²`
                    : `${segmentationMeasurements.pixel_area ?? 0} px`}
                </p>
              </div>
              <div className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                <p className="text-[10px] text-slate-500 font-medium">Mask length</p>
                <p className="text-sm font-bold text-slate-900 mt-0.5">
                  {typeof segmentationMeasurements.metric_length_mm === 'number'
                    ? `${segmentationMeasurements.metric_length_mm} mm`
                    : `${segmentationMeasurements.pixel_length ?? 0} px`}
                </p>
              </div>
              <div className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                <p className="text-[10px] text-slate-500 font-medium">Maximum mask width</p>
                <p className="text-sm font-bold text-slate-900 mt-0.5">
                  {typeof segmentationMeasurements.metric_max_width_mm === 'number'
                    ? `${segmentationMeasurements.metric_max_width_mm} mm`
                    : `${segmentationMeasurements.pixel_max_width ?? 0} px`}
                </p>
              </div>
              <div className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                <p className="text-[10px] text-slate-500 font-medium">Defect pixels</p>
                <p className="text-sm font-bold text-slate-900 mt-0.5">{savedSegmentation?.pixel_count.toLocaleString()}</p>
              </div>
              <p className="col-span-full text-[10px] text-slate-500">
                Geometry is measured from the full-image union of predicted crack and spalling pixels, not cropped to detector boxes.
              </p>
            </div>
          )}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div><p className="text-xs font-semibold text-slate-600 mb-2">Prediction overlay</p><img className="rounded-lg border border-slate-200 w-full max-h-[420px] object-contain bg-slate-950" src={segmentationResult.overlay_url} alt="Segmentation overlay" /></div>
            <div><p className="text-xs font-semibold text-slate-600 mb-2">Class mask</p><img className="rounded-lg border border-slate-200 w-full max-h-[420px] object-contain bg-slate-950" src={segmentationResult.mask_url} alt="Segmentation mask" /></div>
          </div>
          {comparisonResults.length > 0 && (
            <div>
              <h4 className="text-xs font-bold text-slate-800 mb-2">Five-model comparison</h4>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
                {comparisonResults.map((result) => <button key={result.model_id} onClick={() => setSegmentationResult(result)} className="text-left border border-slate-200 hover:border-sky-500 rounded-lg overflow-hidden">
                  <img src={result.overlay_url} alt={`${result.model_name} overlay`} className="w-full aspect-square object-cover" />
                  <div className="p-2 text-[11px]"><p className="font-semibold truncate">{result.model_name}</p><p className="text-red-600">Crack {result.defect_percentages.crack}%</p><p className="text-blue-600">Spalling {result.defect_percentages.spalling}%</p><p className="text-slate-500">{result.inference_time_ms} ms</p></div>
                </button>)}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
