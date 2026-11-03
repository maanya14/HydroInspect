import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { Asset, Component, Inspection } from '../types';
import {
  Upload, ShieldAlert, CheckCircle, AlertTriangle, Eye,
  Sliders, Ruler, RefreshCw, FileText, Check, ArrowRight
} from 'lucide-react';

interface AIDefectAnalysisPageProps {
  initialAssetId?: number;
  initialComponentId?: number;
  onNavigateToReport: (inspectionId: number) => void;
}

export const AIDefectAnalysisPage: React.FC<AIDefectAnalysisPageProps> = ({
  initialAssetId,
  initialComponentId,
  onNavigateToReport,
}) => {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [selectedAssetId, setSelectedAssetId] = useState<number | undefined>(initialAssetId);
  const [selectedComponentId, setSelectedComponentId] = useState<number | undefined>(initialComponentId);
  const [components, setComponents] = useState<Component[]>([]);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [scaleMmPerPixel, setScaleMmPerPixel] = useState<number | undefined>(0.45);
  const [isCalibrated, setIsCalibrated] = useState(true);
  const [inspectionCycle, setInspectionCycle] = useState('Pre-Monsoon');
  const [notes, setNotes] = useState('');

  const [loading, setLoading] = useState(false);
  const [currentInspection, setCurrentInspection] = useState<Inspection | null>(null);

  // Studio Display Mode: 'overlay' | 'original' | 'mask'
  const [displayMode, setDisplayMode] = useState<'overlay' | 'original' | 'mask'>('overlay');

  // Inspector Verification form state
  const [isVerified, setIsVerified] = useState(false);
  const [inspectorNotes, setInspectorNotes] = useState('');
  const [verifiedSuccess, setVerifiedSuccess] = useState(false);

  useEffect(() => {
    api.getAssets().then((data) => {
      setAssets(data);
      if (data.length > 0 && !selectedAssetId) {
        setSelectedAssetId(data[0].id);
      }
    });
  }, []);

  useEffect(() => {
    if (selectedAssetId) {
      api.getComponents(selectedAssetId).then((comps) => {
        setComponents(comps);
        if (comps.length > 0) {
          setSelectedComponentId(comps[0].id);
        }
      });
    }
  }, [selectedAssetId]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const selected = e.target.files[0];
      setFile(selected);
      setPreviewUrl(URL.createObjectURL(selected));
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
      if (isCalibrated && scaleMmPerPixel) {
        formData.append('scale_mm_per_pixel', scaleMmPerPixel.toString());
      }
      formData.append('file', file);

      const inspection = await api.uploadInspection(formData);
      setCurrentInspection(inspection);
      setDisplayMode('overlay');
    } catch (err: any) {
      alert(`AI Inspection failed: ${err.message}`);
    } finally {
      setLoading(false);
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

  const activeDefect = currentInspection?.images?.[0]?.defects?.[0];
  const activeMeas = activeDefect?.measurement;
  const activeSeg = activeDefect?.segmentation;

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
                onChange={(e) => setSelectedAssetId(parseInt(e.target.value))}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
              >
                {assets.length === 0 && <option value="">No dams registered</option>}
                {assets.map((a) => (
                  <option key={a.id} value={a.id}>{a.name}</option>
                ))}
              </select>
              {assets.length === 0 && (
                <p className="text-[11px] text-amber-600 mt-1">
                  ⚠️ No dams registered yet. Please go to &quot;Assets & Structures&quot; to register your dam asset first.
                </p>
              )}
            </div>

            <div>
              <label className="block font-medium text-slate-700 mb-1">Component / Monolith</label>
              <select
                value={selectedComponentId ?? ''}
                onChange={(e) => setSelectedComponentId(parseInt(e.target.value))}
                className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
              >
                {components.map((c) => (
                  <option key={c.id} value={c.id}>{c.name} ({c.identifier_code})</option>
                ))}
              </select>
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
                    AI Overlay & Bounding Boxes
                  </button>
                  <button
                    onClick={() => setDisplayMode('mask')}
                    className={`px-3 py-1 rounded-md font-medium transition ${
                      displayMode === 'mask' ? 'bg-white shadow-sm text-sky-700 font-semibold' : 'text-slate-600'
                    }`}
                  >
                    Binary Segmentation Mask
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
                {displayMode === 'overlay' && activeSeg?.overlay_path && (
                  <img
                    src={`/${activeSeg.overlay_path}`}
                    alt="AI Visual Overlay"
                    className="object-contain max-h-[440px] w-full"
                  />
                )}
                {displayMode === 'mask' && activeSeg?.mask_path && (
                  <img
                    src={`/${activeSeg.mask_path}`}
                    alt="Segmentation Mask"
                    className="object-contain max-h-[440px] w-full bg-black"
                  />
                )}
                {(displayMode === 'original' || !activeSeg?.overlay_path) && currentInspection.images?.[0]?.file_path && (
                  <img
                    src={`/${currentInspection.images[0].file_path}`}
                    alt="Inspection Surface"
                    className="object-contain max-h-[440px] w-full"
                  />
                )}
              </div>

              {/* Defect Metrics Cards */}
              {activeMeas && (
                <div className="space-y-4">
                  <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider">
                    Morphological Defect Quantification & Regulatory Severity
                  </h4>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                    <div className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                      <p className="text-[10px] text-slate-500 font-medium">Distress Type</p>
                      <p className="text-sm font-bold text-rose-600 mt-0.5 uppercase">
                        {activeDefect?.defect_class} ({Math.round((activeDefect?.confidence ?? 0) * 100)}%)
                      </p>
                      <p className="text-[10px] text-slate-400 mt-0.5">{activeSeg?.model_architecture}</p>
                    </div>

                    <div className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                      <p className="text-[10px] text-slate-500 font-medium">Crack Length</p>
                      <p className="text-sm font-bold text-slate-900 mt-0.5">
                        {activeMeas.metric_length_mm ? `${activeMeas.metric_length_mm} mm` : `${activeMeas.pixel_length} px`}
                      </p>
                      <p className="text-[10px] text-slate-400 mt-0.5">Skeletonized medial axis</p>
                    </div>

                    <div className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                      <p className="text-[10px] text-slate-500 font-medium">Max Aperture (Width)</p>
                      <p className="text-sm font-bold text-slate-900 mt-0.5">
                        {activeMeas.metric_max_width_mm ? `${activeMeas.metric_max_width_mm} mm` : `${activeMeas.pixel_max_width} px`}
                      </p>
                      <p className="text-[10px] text-slate-400 mt-0.5">Distance transform max</p>
                    </div>

                    <div className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                      <p className="text-[10px] text-slate-500 font-medium">Defect Surface Area</p>
                      <p className="text-sm font-bold text-slate-900 mt-0.5">
                        {activeMeas.metric_area_cm2 ? `${activeMeas.metric_area_cm2} cm²` : `${activeMeas.pixel_area} px`}
                      </p>
                      <p className="text-[10px] text-slate-400 mt-0.5">Pixel count: {activeMeas.pixel_area}</p>
                    </div>
                  </div>

                  {/* Severity Banner */}
                  <div className="flex items-center justify-between p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs">
                    <div className="flex items-center space-x-2">
                      <AlertTriangle className="w-4 h-4 text-rose-600 flex-shrink-0" />
                      <div>
                        <span className="font-bold text-rose-900">CWC 2017 Severity Classification: </span>
                        <span className="font-semibold text-rose-700">{activeMeas.severity_classification}</span>
                      </div>
                    </div>
                    <button
                      onClick={() => onNavigateToReport(currentInspection.id)}
                      className="px-3 py-1.5 bg-rose-600 hover:bg-rose-700 text-white font-semibold rounded text-xs transition flex items-center space-x-1"
                    >
                      <FileText className="w-3.5 h-3.5" />
                      <span>Compile Report</span>
                    </button>
                  </div>

                  {/* Inspector Human Review Verification Form */}
                  <div className="p-4 border border-slate-200 rounded-lg bg-slate-50/60 space-y-3 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-slate-800">Inspector Human Sign-Off & Verification</span>
                      {verifiedSuccess && (
                        <span className="text-emerald-600 font-semibold flex items-center">
                          <Check className="w-3.5 h-3.5 mr-1" /> Annotation Verified & Logged
                        </span>
                      )}
                    </div>

                    <div className="flex items-center space-x-2">
                      <input
                        type="checkbox"
                        id="verify-check"
                        checked={isVerified}
                        onChange={(e) => setIsVerified(e.target.checked)}
                        className="rounded text-sky-600"
                      />
                      <label htmlFor="verify-check" className="font-medium text-slate-700">
                        I have inspected the AI overlay and verify that the localized crack bounds are accurate.
                      </label>
                    </div>

                    <div>
                      <input
                        type="text"
                        placeholder="Optional inspector field notes or tactile observations..."
                        value={inspectorNotes}
                        onChange={(e) => setInspectorNotes(e.target.value)}
                        className="w-full px-3 py-1.5 border border-slate-300 rounded bg-white"
                      />
                    </div>

                    <button
                      onClick={handleSaveVerification}
                      className="px-3.5 py-1.5 bg-slate-900 hover:bg-slate-800 text-white font-medium rounded text-xs transition"
                    >
                      Commit Inspector Verification
                    </button>
                  </div>
                </div>
              )}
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
    </div>
  );
};
