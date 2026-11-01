import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { Inspection } from '../types';
import {
  FileText, Download, Plus, CheckCircle2,
  Calendar, Landmark, ExternalLink, RefreshCw
} from 'lucide-react';

interface ReportsPageProps {
  initialInspectionId?: number;
}

export const ReportsPage: React.FC<ReportsPageProps> = ({ initialInspectionId }) => {
  const [reports, setReports] = useState<any[]>([]);
  const [inspections, setInspections] = useState<Inspection[]>([]);
  const [selectedInspectionId, setSelectedInspectionId] = useState<number | undefined>(initialInspectionId);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);

  const loadData = () => {
    setLoading(true);
    Promise.all([api.listReports(), api.getInspections()])
      .then(([repList, insList]) => {
        setReports(repList);
        setInspections(insList);
        if (insList.length > 0 && !selectedInspectionId) {
          setSelectedInspectionId(insList[0].id);
        }
      })
      .catch((err) => console.error('Failed to load reports', err))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleGenerateReport = async () => {
    if (!selectedInspectionId) return;
    setGenerating(true);
    try {
      await api.generateReport(selectedInspectionId);
      loadData();
    } catch (err: any) {
      alert(`Report compilation failed: ${err.message}`);
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight">Audit-Ready Engineering Inspection Reports</h2>
          <p className="text-xs text-slate-500 mt-1">
            Downloadable PDF reports structured under Central Water Commission (CWC) guidelines with side-by-side visual evidence, measurements, and citations.
          </p>
        </div>

        {/* Generate Card */}
        <div className="flex items-center space-x-2">
          <select
            value={selectedInspectionId ?? ''}
            onChange={(e) => setSelectedInspectionId(parseInt(e.target.value))}
            className="text-xs border border-slate-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-1 focus:ring-sky-500"
          >
            {inspections.map((i) => (
              <option key={i.id} value={i.id}>
                Inspection #{i.id} • {i.asset_name} ({i.inspection_date})
              </option>
            ))}
          </select>

          <button
            onClick={handleGenerateReport}
            disabled={generating || !selectedInspectionId}
            className={`px-4 py-2 rounded-lg text-xs font-semibold text-white shadow-sm transition flex items-center space-x-1.5 ${
              generating ? 'bg-slate-400 cursor-not-allowed' : 'bg-sky-600 hover:bg-sky-700'
            }`}
          >
            {generating ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                <span>Compiling PDF...</span>
              </>
            ) : (
              <>
                <Plus className="w-4 h-4" />
                <span>Compile New Report</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Reports Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
              <tr>
                <th className="py-3 px-4">Report ID</th>
                <th className="py-3 px-4">Document Title</th>
                <th className="py-3 px-4">Inspection Link</th>
                <th className="py-3 px-4">Lead Inspector</th>
                <th className="py-3 px-4">Generated Timestamp</th>
                <th className="py-3 px-4">Format</th>
                <th className="py-3 px-4 text-right">Download</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {reports.length > 0 ? (
                reports.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50/70 transition">
                    <td className="py-3 px-4 font-mono font-bold text-slate-900">#HI-REP-{r.id}</td>
                    <td className="py-3 px-4 font-semibold text-slate-900">{r.title}</td>
                    <td className="py-3 px-4 font-mono text-sky-700">Inspection #{r.inspection_id}</td>
                    <td className="py-3 px-4 text-slate-600">{r.generated_by}</td>
                    <td className="py-3 px-4 text-slate-500 font-mono text-[11px]">
                      {r.created_at ? new Date(r.created_at).toLocaleString() : 'Just now'}
                    </td>
                    <td className="py-3 px-4">
                      <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-rose-50 text-rose-700 border border-rose-200 uppercase">
                        PDF (Vector)
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right">
                      <a
                        href={`/api/reports/download/${r.id}`}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center space-x-1.5 px-3 py-1.5 bg-slate-900 hover:bg-slate-800 text-white rounded font-medium text-xs shadow-xs transition"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Download PDF</span>
                      </a>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={7} className="py-12 text-center text-slate-400">
                    No PDF reports generated yet. Click "Compile New Report" above to generate a formal document.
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
