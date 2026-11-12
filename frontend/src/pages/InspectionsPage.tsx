import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { Inspection, Asset } from '../types';
import {
  History, ShieldAlert, GitCompare, FileText, CheckCircle2,
  Calendar, Layers, Filter, Eye, ChevronRight, Trash2
} from 'lucide-react';

interface InspectionsPageProps {
  onSelectInspection: (id: number) => void;
  onCompareWith: (refId: number) => void;
  onGenerateReport: (id: number) => void;
}

export const InspectionsPage: React.FC<InspectionsPageProps> = ({
  onSelectInspection,
  onCompareWith,
  onGenerateReport,
}) => {
  const [inspections, setInspections] = useState<Inspection[]>([]);
  const [assets, setAssets] = useState<Asset[]>([]);
  const [selectedAssetId, setSelectedAssetId] = useState<number | undefined>(undefined);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [deletingInspectionId, setDeletingInspectionId] = useState<number | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setLoadError(null);
    Promise.all([api.getInspections(selectedAssetId), api.getAssets()])
      .then(([insList, assetList]) => {
        if (!active) return;
        setInspections(insList);
        setAssets(assetList);
      })
      .catch((err) => {
        console.error('Failed to load inspections', err);
        if (active) setLoadError(err instanceof Error ? err.message : 'Failed to load inspection records.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, [selectedAssetId]);

  const handleDeleteInspection = async (inspection: Inspection) => {
    const confirmed = window.confirm(
      `Permanently delete inspection #${inspection.id} and its associated findings, reports, and comparisons? The dam and component will not be deleted.`
    );
    if (!confirmed) return;

    setDeletingInspectionId(inspection.id);
    try {
      await api.deleteInspection(inspection.id);
      setInspections((current) => current.filter((item) => item.id !== inspection.id));
    } catch (err) {
      console.error('Failed to delete inspection', err);
      window.alert(err instanceof Error ? `Could not delete inspection: ${err.message}` : 'Could not delete inspection.');
    } finally {
      setDeletingInspectionId(null);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight">Inspection History & Timeline</h2>
          <p className="text-xs text-slate-500 mt-1">
            Chronological log of visual dam inspections, multi-stage AI detections, and calibration metadata.
          </p>
        </div>

        {/* Dam Filter */}
        <div className="flex items-center space-x-2">
          <Filter className="w-4 h-4 text-slate-400" />
          <select
            value={selectedAssetId ?? ''}
            onChange={(e) => setSelectedAssetId(e.target.value ? parseInt(e.target.value) : undefined)}
            className="text-xs border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
          >
            <option value="">All Dams & Assets</option>
            {assets.map((a) => (
              <option key={a.id} value={a.id}>{a.name}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Inspections Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
              <tr>
                <th className="py-3 px-4">Inspection ID</th>
                <th className="py-3 px-4">Dam Asset</th>
                <th className="py-3 px-4">Component Section</th>
                <th className="py-3 px-4">Date & Cycle</th>
                <th className="py-3 px-4">Detected Distress</th>
                <th className="py-3 px-4">Aperture / Length</th>
                <th className="py-3 px-4">Calibration</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {loading ? (
                <tr><td colSpan={8} className="py-12 text-center text-slate-400">Loading inspection records…</td></tr>
              ) : loadError ? (
                <tr><td colSpan={8} role="alert" className="py-12 text-center text-rose-600">Could not load inspection records: {loadError}</td></tr>
              ) : inspections.length > 0 ? (
                inspections.map((ins) => {
                  const image = ins.images?.[0];
                  const firstDefect = image?.defects?.[0];
                  const meas = firstDefect?.measurement ?? image?.segmentation_result?.measurements;
                  const usesWholeImageMask = !firstDefect?.measurement && Boolean(image?.segmentation_result);
                  return (
                    <tr key={ins.id} className="hover:bg-slate-50/70 transition">
                      <td className="py-3 px-4 font-mono font-bold text-slate-900">#{ins.id}</td>
                      <td className="py-3 px-4 font-semibold text-slate-900">{ins.asset_name}</td>
                      <td className="py-3 px-4 text-slate-700">{ins.component_name}</td>
                      <td className="py-3 px-4">
                        <div className="flex flex-col">
                          <span className="font-mono text-slate-900 font-medium">{ins.inspection_date}</span>
                          <span className="text-[10px] text-slate-400">{ins.inspection_cycle}</span>
                        </div>
                      </td>
                      <td className="py-3 px-4">
                        {firstDefect ? (
                          <span className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                            firstDefect.defect_class === 'crack'
                              ? 'bg-rose-50 text-rose-700 border-rose-200'
                              : 'bg-amber-50 text-amber-700 border-amber-200'
                          }`}>
                            {firstDefect.defect_class.toUpperCase()} ({Math.round(firstDefect.confidence * 100)}%)
                          </span>
                        ) : (
                          <span className="text-slate-400">None detected</span>
                        )}
                      </td>
                      <td className="py-3 px-4 text-slate-600">
                        {meas ? (
                          <div>
                            <span className="font-semibold text-slate-800">
                              {typeof meas.metric_max_width_mm === 'number' ? `${meas.metric_max_width_mm} mm` : `${meas.pixel_max_width} px`}
                            </span>
                            <span className="text-[10px] text-slate-400 block">
                              Length: {typeof meas.metric_length_mm === 'number' ? `${meas.metric_length_mm} mm` : `${meas.pixel_length} px`}
                            </span>
                            {usesWholeImageMask && (
                              <span className="text-[10px] text-slate-400 block">Whole-image segmentation mask</span>
                            )}
                          </div>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="py-3 px-4">
                        {ins.images?.[0]?.is_calibrated ? (
                          <span className="inline-flex items-center text-[10px] font-semibold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200">
                            <CheckCircle2 className="w-3 h-3 mr-1" /> Calibrated
                          </span>
                        ) : (
                          <span className="text-[10px] text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
                            Uncalibrated
                          </span>
                        )}
                      </td>
                      <td className="py-3 px-4 text-right">
                        <div className="flex items-center justify-end space-x-1.5">
                          <button
                            onClick={() => onSelectInspection(ins.id)}
                            title="Open in AI Vision Studio"
                            className="p-1.5 text-slate-600 hover:text-sky-600 hover:bg-slate-100 rounded transition"
                          >
                            <Eye className="w-4 h-4" />
                          </button>
                          <button
                            onClick={() => onCompareWith(ins.id)}
                            title="Compare with another inspection"
                            className="p-1.5 text-slate-600 hover:text-emerald-600 hover:bg-slate-100 rounded transition"
                          >
                            <GitCompare className="w-4 h-4" />
                          </button>
                          <button
                            onClick={() => onGenerateReport(ins.id)}
                            title="Generate PDF Report"
                            className="p-1.5 text-slate-600 hover:text-indigo-600 hover:bg-slate-100 rounded transition"
                          >
                            <FileText className="w-4 h-4" />
                          </button>
                          <button
                            onClick={() => handleDeleteInspection(ins)}
                            title="Delete inspection"
                            aria-label={`Delete inspection ${ins.id}`}
                            disabled={deletingInspectionId === ins.id}
                            className="p-1.5 text-slate-600 hover:text-rose-600 hover:bg-rose-50 rounded transition disabled:opacity-50"
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              ) : (
                <tr>
                  <td colSpan={8} className="py-12 text-center text-slate-400">
                    No inspection records found. Use AI Defect Analysis to ingest inspection images.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
