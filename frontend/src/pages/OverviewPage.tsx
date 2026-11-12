import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { DashboardStats } from '../types';
import {
  Landmark, ShieldAlert, History, AlertTriangle, ArrowRight,
  Activity, CheckCircle, FileText, CheckCircle2, ChevronRight
} from 'lucide-react';

interface OverviewPageProps {
  onNavigate: (tab: any) => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({ onNavigate }) => {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.getDashboardStats()
      .then(setStats)
      .catch((err) => console.error('Dashboard load error:', err))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center space-x-2 text-xs font-semibold px-2.5 py-1 bg-sky-50 text-sky-700 rounded-md mb-2 border border-sky-100">
            <span>Official Inspection Portal</span>
            <span>•</span>
            <span>CWC / DRIP Protocol</span>
          </div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight">
            Hydropower Infrastructure Inspection & Decision Support
          </h2>
          <p className="text-sm text-slate-500 mt-1 max-w-2xl">
            Integrated platform uniting Multi-Stage Computer Vision, SIFT Longitudinal Comparison,
            Domain-Grounded RAG (CWC Guidelines), and Agentic Decision Support.
          </p>
        </div>
        <div className="flex items-center space-x-3">
          <button
            onClick={() => onNavigate('analysis')}
            className="px-4 py-2.5 bg-sky-600 hover:bg-sky-700 text-white text-xs font-medium rounded-lg shadow-sm transition flex items-center space-x-2"
          >
            <ShieldAlert className="w-4 h-4" />
            <span>New AI Inspection</span>
          </button>
          <button
            onClick={() => onNavigate('copilot')}
            className="px-4 py-2.5 bg-slate-900 hover:bg-slate-800 text-white text-xs font-medium rounded-lg shadow-sm transition flex items-center space-x-2"
          >
            <span>Launch Copilot</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Statutory Safety Disclaimer */}
      <div className="bg-amber-50/70 border-l-4 border-amber-500 p-4 rounded-r-xl text-amber-900 text-xs">
        <div className="flex items-start space-x-3">
          <AlertTriangle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
          <div>
            <span className="font-bold">Statutory Dam Safety Disclaimer:</span> HydroInspect is an AI-assisted inspection tool.
            Model detections, geometric measurements, and guideline citations are observational evidence only.
            This platform does <b>not</b> certify structural safety or predict dam collapse. Final validation requires sign-off by a licensed Dam Safety Officer.
          </div>
        </div>
      </div>

      {/* Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex items-center justify-between">
          <div>
            <p className="text-xs font-medium text-slate-500">Registered Dams</p>
            <p className="text-2xl font-bold text-slate-900 mt-1">{loading ? '...' : (stats?.total_assets ?? 0)}</p>
            <p className="text-[11px] text-slate-400 mt-1">Infrastructure assets registered</p>
          </div>
          <div className="w-12 h-12 bg-sky-50 rounded-lg flex items-center justify-center text-sky-600">
            <Landmark className="w-6 h-6" />
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex items-center justify-between">
          <div>
            <p className="text-xs font-medium text-slate-500">Inspection Events</p>
            <p className="text-2xl font-bold text-slate-900 mt-1">{loading ? '...' : (stats?.total_inspections ?? 0)}</p>
            <p className="text-[11px] text-emerald-600 font-medium mt-1">Inspection cycles recorded</p>
          </div>
          <div className="w-12 h-12 bg-emerald-50 rounded-lg flex items-center justify-center text-emerald-600">
            <History className="w-6 h-6" />
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex items-center justify-between">
          <div>
            <p className="text-xs font-medium text-slate-500">Detected Defects</p>
            <p className="text-2xl font-bold text-slate-900 mt-1">{loading ? '...' : (stats?.total_defects ?? 0)}</p>
            <p className="text-[11px] text-rose-600 font-medium mt-1">
              {stats?.total_defects
                ? `${stats.verified_defects} inspector-verified · ${stats.total_defects - stats.verified_defects} awaiting verification`
                : 'No detections recorded'}
            </p>
          </div>
          <div className="w-12 h-12 bg-rose-50 rounded-lg flex items-center justify-center text-rose-600">
            <ShieldAlert className="w-6 h-6" />
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex items-center justify-between">
          <div>
            <p className="text-xs font-medium text-slate-500">Inspections Pending Review</p>
            <p className="text-2xl font-bold text-slate-900 mt-1">{loading ? '...' : (stats?.pending_reviews ?? 0)}</p>
            <p className="text-[11px] text-slate-400 mt-1">Inspection records awaiting review</p>
          </div>
          <div className="w-12 h-12 bg-amber-50 rounded-lg flex items-center justify-center text-amber-600">
            <CheckCircle className="w-6 h-6" />
          </div>
        </div>
      </div>

      {/* Two Column Layout: Defect Distribution & Research Highlights */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Defect Breakdown */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm lg:col-span-1 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <h3 className="text-sm font-bold text-slate-900">Distress Classification</h3>
            <span className="text-[11px] text-slate-400">Dam Domain</span>
          </div>

          {(() => {
            const crackCount = stats?.defect_distribution?.crack ?? 0;
            const spallingCount = stats?.defect_distribution?.spalling ?? 0;
            const totalDefects = (stats?.total_defects ?? 0);
            const crackPct = totalDefects > 0 ? Math.round((crackCount / totalDefects) * 100) : 0;
            const spallingPct = totalDefects > 0 ? Math.round((spallingCount / totalDefects) * 100) : 0;
            const moderateCount = stats?.severity_distribution?.['Moderate (0.5mm - 2.0mm)'] ?? 0;
            const criticalCount = stats?.severity_distribution?.['Critical (> 2.0mm)'] ?? 0;

            return (
              <>
                <div className="space-y-3">
                  <div>
                    <div className="flex justify-between text-xs font-medium mb-1">
                      <span className="text-slate-700 flex items-center">
                        <span className="w-2.5 h-2.5 rounded-full bg-rose-500 mr-2"></span>
                        Structural Cracks
                      </span>
                      <span className="font-semibold text-slate-900">{crackCount} ({crackPct}%)</span>
                    </div>
                    <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                      <div className="bg-rose-500 h-2 rounded-full transition-all" style={{ width: `${crackPct}%` }}></div>
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between text-xs font-medium mb-1">
                      <span className="text-slate-700 flex items-center">
                        <span className="w-2.5 h-2.5 rounded-full bg-amber-500 mr-2"></span>
                        Concrete Spalling / Cavitation
                      </span>
                      <span className="font-semibold text-slate-900">{spallingCount} ({spallingPct}%)</span>
                    </div>
                    <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                      <div className="bg-amber-500 h-2 rounded-full transition-all" style={{ width: `${spallingPct}%` }}></div>
                    </div>
                  </div>
                </div>

                <div className="pt-3 border-t border-slate-100">
                  <h4 className="text-xs font-semibold text-slate-800 mb-2">Severity Breakdown (CWC 2017)</h4>
                  <div className="grid grid-cols-2 gap-2 text-center text-xs">
                    <div className="bg-slate-50 p-2 rounded-lg border border-slate-100">
                      <p className="text-[11px] text-slate-500">Moderate (0.5 - 2mm)</p>
                      <p className="font-bold text-amber-600 mt-0.5">{moderateCount}</p>
                    </div>
                    <div className="bg-slate-50 p-2 rounded-lg border border-slate-100">
                      <p className="text-[11px] text-slate-500">Critical (&gt; 2.0mm)</p>
                      <p className="font-bold text-rose-600 mt-0.5">{criticalCount}</p>
                    </div>
                  </div>
                </div>
              </>
            );
          })()}
        </div>

        {/* 4 Pillars of HydroInspect */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm lg:col-span-2 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <h3 className="text-sm font-bold text-slate-900">HydroInspect 4 Core Architectural Pillars</h3>
            <span className="text-[11px] text-sky-600 font-medium">B.Tech Major Project</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            <div className="p-3.5 rounded-lg border border-slate-200/80 bg-slate-50/50 hover:bg-slate-50 transition">
              <div className="font-semibold text-slate-900 flex items-center space-x-2">
                <ShieldAlert className="w-4 h-4 text-sky-600" />
                <span>1. Multi-Stage Computer Vision</span>
              </div>
              <p className="text-slate-600 mt-1 text-[11px] leading-relaxed">
                MobileNetV3 classification + FPN anchor-free defect detection + HybridCrackTrNet (CNN-Transformer) pixel segmentation with morphological skeleton length & aperture measurement.
              </p>
            </div>

            <div className="p-3.5 rounded-lg border border-slate-200/80 bg-slate-50/50 hover:bg-slate-50 transition">
              <div className="font-semibold text-slate-900 flex items-center space-x-2">
                <Activity className="w-4 h-4 text-emerald-600" />
                <span>2. Longitudinal Comparison Engine</span>
              </div>
              <p className="text-slate-600 mt-1 text-[11px] leading-relaxed">
                SIFT/ORB feature matching, RANSAC homography warping, structural difference maps, and defect area change tracking with safety-gated uncertainty warnings.
              </p>
            </div>

            <div className="p-3.5 rounded-lg border border-slate-200/80 bg-slate-50/50 hover:bg-slate-50 transition">
              <div className="font-semibold text-slate-900 flex items-center space-x-2">
                <FileText className="w-4 h-4 text-indigo-600" />
                <span>3. Domain-Grounded RAG Guidance</span>
              </div>
              <p className="text-slate-600 mt-1 text-[11px] leading-relaxed">
                Hybrid BM25 + dense semantic vector search over CWC Guidelines for Safety Inspection of Dams (June 2017) and DRIP manuals, providing section and page citations.
              </p>
            </div>

            <div className="p-3.5 rounded-lg border border-slate-200/80 bg-slate-50/50 hover:bg-slate-50 transition">
              <div className="font-semibold text-slate-900 flex items-center space-x-2">
                <CheckCircle2 className="w-4 h-4 text-amber-600" />
                <span>4. Agentic Inspection Copilot</span>
              </div>
              <p className="text-slate-600 mt-1 text-[11px] leading-relaxed">
                Deterministic ReAct orchestrator coordinating 8 explicit tools (`detect_defects`, `segment_defect`, `measure_defect`, `compare_inspections`, `search_guidelines`) with full audit logs.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Recent Inspections Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-5 border-b border-slate-100 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Recent Inspection Records</h3>
            <p className="text-xs text-slate-500">Persistent component-linked history from relational database</p>
          </div>
          <button
            onClick={() => onNavigate('inspections')}
            className="text-xs font-semibold text-sky-600 hover:text-sky-700 flex items-center space-x-1"
          >
            <span>View All Records</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 font-medium border-b border-slate-100">
              <tr>
                <th className="py-3 px-4">Dam Asset</th>
                <th className="py-3 px-4">Component</th>
                <th className="py-3 px-4">Date</th>
                <th className="py-3 px-4">Cycle</th>
                <th className="py-3 px-4">Defects</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Inspector</th>
                <th className="py-3 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(!stats?.recent_inspections || stats.recent_inspections.length === 0) ? (
                <tr>
                  <td colSpan={8} className="py-8 text-center text-slate-400">
                    No inspection records logged yet. Click &quot;+ New Inspection&quot; above to log an inspection or run AI analysis.
                  </td>
                </tr>
              ) : (
                stats.recent_inspections.map((ins) => (
                  <tr key={ins.id} className="hover:bg-slate-50/60 transition">
                    <td className="py-3 px-4 font-semibold text-slate-900">{ins.asset_name}</td>
                    <td className="py-3 px-4 text-slate-700">{ins.component_name}</td>
                    <td className="py-3 px-4 text-slate-600 font-mono text-[11px]">{ins.inspection_date}</td>
                    <td className="py-3 px-4">
                      <span className="px-2 py-0.5 rounded text-[10px] font-medium bg-slate-100 text-slate-700">
                        {ins.inspection_cycle}
                      </span>
                    </td>
                    <td className="py-3 px-4">
                      <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-rose-50 text-rose-700 border border-rose-100">
                        {ins.defect_count} Detected
                      </span>
                    </td>
                    <td className="py-3 px-4">
                      <span className="inline-flex items-center text-emerald-600 text-[11px] font-medium">
                        <CheckCircle className="w-3.5 h-3.5 mr-1" /> Completed
                      </span>
                    </td>
                    <td className="py-3 px-4 text-slate-600">{ins.inspector_name}</td>
                    <td className="py-3 px-4 text-right">
                      <button
                        onClick={() => onNavigate('inspections')}
                        className="px-2.5 py-1 text-[11px] font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded transition"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
