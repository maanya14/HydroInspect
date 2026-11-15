import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { Inspection, ComparisonResult } from '../types';
import {
  GitCompare, AlertTriangle, CheckCircle2, RefreshCw,
  ArrowRight, ShieldAlert, Sparkles, Activity
} from 'lucide-react';

interface HistoricalComparisonPageProps {
  initialRefId?: number;
}

export const HistoricalComparisonPage: React.FC<HistoricalComparisonPageProps> = ({ initialRefId }) => {
  const [inspections, setInspections] = useState<Inspection[]>([]);
  const [refId, setRefId] = useState<number | undefined>(initialRefId);
  const [targetId, setTargetId] = useState<number | undefined>(undefined);
  const [loading, setLoading] = useState(false);
  const [comparison, setComparison] = useState<ComparisonResult | null>(null);

  useEffect(() => {
    api.getInspections().then((data) => {
      setInspections(data);
      if (data.length >= 2) {
        if (!refId) setRefId(data[1].id);
        if (!targetId) setTargetId(data[0].id);
      }
    });
  }, []);

  const handleRunComparison = async () => {
    if (!refId || !targetId || refId === targetId) {
      alert('Please select two distinct inspection records to compare.');
      return;
    }

    setLoading(true);
    try {
      // Find component id
      const targetIns = inspections.find((i) => i.id === targetId);
      const compId = targetIns?.component_id || 1;
      const res = await api.compareInspections(refId, targetId, compId);
      setComparison(res);
    } catch (err: any) {
      alert(`Registration failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const refIns = inspections.find((i) => i.id === refId);
  const targetIns = inspections.find((i) => i.id === targetId);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold text-slate-900 tracking-tight">Longitudinal Defect Progression & SIFT Registration</h2>
        <p className="text-xs text-slate-500 mt-1">
          Compare repeat observations of the same physical concrete dam surface over time using keypoint homography and mask differencing.
        </p>
      </div>

      {/* Selector Card */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div>
            <label className="block font-semibold text-slate-700 mb-1">Baseline Inspection (t₀ - Earlier)</label>
            <select
              value={refId ?? ''}
              onChange={(e) => setRefId(parseInt(e.target.value))}
              className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
            >
              <option value="">Select Reference Inspection</option>
              {inspections.map((i) => (
                <option key={i.id} value={i.id}>
                  #{i.id} • {i.asset_name} • {i.component_name} ({i.inspection_date} - {i.inspection_cycle})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block font-semibold text-slate-700 mb-1">Target Inspection (t₁ - Follow-up)</label>
            <select
              value={targetId ?? ''}
              onChange={(e) => setTargetId(parseInt(e.target.value))}
              className="w-full px-3 py-2 border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
            >
              <option value="">Select Target Inspection</option>
              {inspections.map((i) => (
                <option key={i.id} value={i.id}>
                  #{i.id} • {i.asset_name} • {i.component_name} ({i.inspection_date} - {i.inspection_cycle})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex justify-end">
          <button
            onClick={handleRunComparison}
            disabled={loading || !refId || !targetId || refId === targetId}
            className={`px-4 py-2.5 rounded-lg text-xs font-semibold text-white shadow-sm transition flex items-center space-x-2 ${
              loading || !refId || !targetId || refId === targetId
                ? 'bg-slate-400 cursor-not-allowed'
                : 'bg-emerald-600 hover:bg-emerald-700'
            }`}
          >
            {loading ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                <span>Aligning & Registering Images...</span>
              </>
            ) : (
              <>
                <GitCompare className="w-4 h-4" />
                <span>Execute Longitudinal Registration</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Uncertainty Alert Warning (if triggered) */}
      {comparison?.uncertainty_warning && (
        <div className="p-4 bg-amber-50 border-l-4 border-amber-500 rounded-r-xl text-amber-900 text-xs flex items-start space-x-3">
          <AlertTriangle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
          <div>
            <span className="font-bold">Uncertainty Alert:</span> {comparison.uncertainty_warning}
            <p className="mt-1 text-[11px] text-amber-700">
              The system refuses to report false crack growth when lighting, scale, or camera angles differ radically.
            </p>
          </div>
        </div>
      )}

      {/* Comparison Results Grid */}
      {comparison && (
        <div className="space-y-6">
          {/* Metrics Summary Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <p className="text-[10px] text-slate-500 font-medium">Alignment Quality</p>
              <div className="flex items-center space-x-1.5 mt-1">
                <span className={`w-2.5 h-2.5 rounded-full ${comparison.alignment_quality === 'HIGH' ? 'bg-emerald-500' : 'bg-amber-500'}`}></span>
                <span className="font-bold text-slate-900 text-sm">{comparison.alignment_quality}</span>
              </div>
              <p className="text-[10px] text-slate-400 mt-1">Inliers: {comparison.inliers_count} points</p>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <p className="text-[10px] text-slate-500 font-medium">Defect Surface Change</p>
              <p className={`text-base font-bold mt-1 ${
                comparison.area_change_percentage === null
                  ? 'text-slate-500'
                  : comparison.area_change_percentage > 5
                    ? 'text-rose-600'
                    : 'text-emerald-600'
              }`}>
                {comparison.area_change_percentage === null
                  ? 'Not available'
                  : comparison.area_change_percentage > 0
                    ? `+${comparison.area_change_percentage}%`
                    : `${comparison.area_change_percentage}%`}
              </p>
              <p className="text-[10px] text-slate-400 mt-1" title={comparison.metric_warning}>
                {comparison.previous_area_pixels === null || comparison.current_area_pixels === null
                  ? comparison.metric_warning || 'Requires reliable alignment and segmentation masks'
                  : `${comparison.previous_area_pixels} px → ${comparison.current_area_pixels} px`}
              </p>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <p className="text-[10px] text-slate-500 font-medium">Feature Matches</p>
              <p className="text-base font-bold text-slate-900 mt-1">{comparison.good_match_count} good</p>
              <p className="text-[10px] text-slate-400 mt-1">{comparison.raw_match_count} raw FLANN matches</p>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <p className="text-[10px] text-slate-500 font-medium">Progression Trend</p>
              <p className="text-xs font-bold text-slate-900 mt-1 truncate">{comparison.progression_trend}</p>
              <p className="text-[10px] text-slate-400 mt-1">Structural Assessment</p>
            </div>
          </div>

          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider">Registration Diagnostics</h3>
              <p className="text-[10px] text-slate-500">
                {comparison.feature_detector} · Lowe {comparison.lowe_ratio.toFixed(2)} · RANSAC {comparison.ransac_threshold}px · {comparison.preprocessing}
              </p>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
              <div>
                <p className="text-[10px] text-slate-500">Detected keypoints</p>
                <p className="font-semibold text-slate-800">{comparison.keypoints_prev} / {comparison.keypoints_curr}</p>
              </div>
              <div>
                <p className="text-[10px] text-slate-500">Raw matches</p>
                <p className="font-semibold text-slate-800">{comparison.raw_match_count}</p>
              </div>
              <div>
                <p className="text-[10px] text-slate-500">Good matches / required</p>
                <p className="font-semibold text-slate-800">{comparison.good_match_count} / {comparison.min_match_count}</p>
              </div>
              <div>
                <p className="text-[10px] text-slate-500">RANSAC inliers</p>
                <p className="font-semibold text-slate-800">
                  {comparison.ransac_attempted
                    ? `${comparison.inliers_count} (${(comparison.inlier_ratio * 100).toFixed(0)}%)`
                    : 'Not run (<4 matches)'}
                </p>
              </div>
              <div>
                <p className="text-[10px] text-slate-500">Median reprojection error</p>
                <p className="font-semibold text-slate-800">
                  {comparison.median_reprojection_error === null
                    ? 'Unavailable'
                    : `${comparison.median_reprojection_error.toFixed(2)} px`}
                </p>
              </div>
            </div>
          </div>

          {/* Visual Registration Quad View */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
            <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider">
              Visual Registration & Structural Difference Maps
            </h3>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {/* Baseline Image */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
                  <span>Baseline (t₀: {refIns?.inspection_date})</span>
                  <span className="text-[10px] text-slate-400">Original Reference Frame</span>
                </div>
                <div className="bg-slate-950 rounded-lg overflow-hidden border border-slate-800 aspect-video flex items-center justify-center">
                  {refIns?.images?.[0]?.file_path && (
                    <img
                      src={`/${refIns.images[0].file_path}`}
                      alt="Baseline Inspection"
                      className="object-contain w-full h-full"
                    />
                  )}
                </div>
              </div>

              {/* Target Image */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
                  <span>Follow-up (t₁: {targetIns?.inspection_date})</span>
                  <span className="text-[10px] text-slate-400">Current Target Frame</span>
                </div>
                <div className="bg-slate-950 rounded-lg overflow-hidden border border-slate-800 aspect-video flex items-center justify-center">
                  {targetIns?.images?.[0]?.file_path && (
                    <img
                      src={`/${targetIns.images[0].file_path}`}
                      alt="Target Inspection"
                      className="object-contain w-full h-full"
                    />
                  )}
                </div>
              </div>

              {/* Aligned / Warped Overlay */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
                  <span>Homography Perspective Warping</span>
                  <span className={`text-[10px] font-medium ${
                    comparison.alignment_status === 'SUCCESS' ? 'text-sky-600' : 'text-amber-600'
                  }`}>
                    {comparison.alignment_status === 'SUCCESS' ? 'SIFT RANSAC Registered' : 'Unaligned source frame'}
                  </span>
                </div>
                <div className="bg-slate-950 rounded-lg overflow-hidden border border-slate-800 aspect-video flex items-center justify-center">
                  {comparison.aligned_image_url ? (
                    <img
                      src={`/${comparison.aligned_image_url}`}
                      alt="Aligned Previous View"
                      className="object-contain w-full h-full"
                    />
                  ) : (
                    <div className="text-xs text-slate-500">No aligned frame: registration was unreliable</div>
                  )}
                </div>
              </div>

              {/* Difference Map */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
                  <span>Structural Difference Map (Progression)</span>
                  <span className="text-[10px] text-slate-500 font-medium">Image-level difference, not defect-only</span>
                </div>
                <div className="bg-slate-950 rounded-lg overflow-hidden border border-slate-800 aspect-video flex items-center justify-center">
                  {comparison.diff_mask_url ? (
                    <img
                      src={`/${comparison.diff_mask_url}`}
                      alt="Difference Heatmap"
                      className="object-contain w-full h-full bg-black"
                    />
                  ) : (
                    <div className="text-xs text-slate-500">Difference map unavailable</div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
