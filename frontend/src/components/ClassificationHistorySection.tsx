import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { ClassificationEpochRecord } from '../types';
import { LineChart } from './LineChart';
import { RefreshCw, Award } from 'lucide-react';

type ModelId = 'mobilenet_v3' | 'resnet18';

const MODEL_OPTIONS: { id: ModelId; label: string }[] = [
  { id: 'mobilenet_v3', label: 'MobileNetV3' },
  { id: 'resnet18', label: 'ResNet18' },
];

const CHART_COLORS = {
  accuracy:  '#0ea5e9', // sky-500
  precision: '#10b981', // emerald-500
  recall:    '#f59e0b', // amber-500
  f1:        '#f43f5e', // rose-500
  loss:      '#64748b', // slate-500
};

/**
 * Classification Training History section.
 * Displays epoch-wise metric charts, best-epoch summary, confusion matrix,
 * and per-class performance for MobileNetV3 and ResNet18 classifiers.
 *
 * All data is loaded dynamically from the backend – nothing is hard-coded.
 */
export const ClassificationHistorySection: React.FC = () => {
  const [modelId, setModelId] = useState<ModelId>('mobilenet_v3');
  const [history, setHistory] = useState<ClassificationEpochRecord[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    setHistory(null);
    api
      .getClassificationHistory(modelId)
      .then((data) => {
        // Backend returns raw array of epoch records
        setHistory(Array.isArray(data) ? data : []);
      })
      .catch((err) => setError(err?.message || 'Failed to load training history'))
      .finally(() => setLoading(false));
  }, [modelId]);

  // ──────────── derived values ────────────
  const bestEpoch = history?.reduce<ClassificationEpochRecord | undefined>(
    (best, cur) => (cur.f1_score > (best?.f1_score ?? -Infinity) ? cur : best),
    undefined,
  );

  const epochs = history?.map((h) => h.epoch) ?? [];
  const pct = (v: number) => `${(v * 100).toFixed(2)}%`;
  const fmtPct = (v: number) => (v * 100).toFixed(1);
  const fmtLoss = (v: number) => v.toFixed(4);

  // Confusion-matrix class labels (derive from per_class if available)
  const classLabels = bestEpoch?.per_class?.map((c) => c.class_name) ?? ['crack', 'non_crack'];

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
        <div>
          <h3 className="text-sm font-bold text-slate-900">Classification Training History</h3>
          <p className="text-[11px] text-slate-500">Epoch-wise metrics loaded from training history JSON files</p>
        </div>
        <select
          value={modelId}
          onChange={(e) => setModelId(e.target.value as ModelId)}
          className="border border-slate-200 rounded-md px-2.5 py-1 text-xs font-medium text-slate-700 bg-white focus:outline-none focus:ring-2 focus:ring-sky-300"
        >
          {MODEL_OPTIONS.map((m) => (
            <option key={m.id} value={m.id}>{m.label}</option>
          ))}
        </select>
      </div>

      {/* Loading state */}
      {loading && (
        <div className="flex items-center justify-center space-x-2 py-8 text-slate-500 text-xs">
          <RefreshCw className="w-4 h-4 animate-spin" />
          <span>Loading training history…</span>
        </div>
      )}

      {/* Error state */}
      {error && !loading && (
        <p className="text-xs text-rose-600 py-4 text-center">{error}</p>
      )}

      {/* Empty state */}
      {!loading && !error && history && history.length === 0 && (
        <p className="text-xs text-slate-500 py-4 text-center">No training history found for this model.</p>
      )}

      {/* Data loaded */}
      {!loading && !error && history && history.length > 0 && (
        <>
          {/* ── Metric line charts ── */}
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">
            <LineChart
              title="Accuracy (%)"
              data={history.map((r) => r.accuracy * 100)}
              labels={epochs}
              color={CHART_COLORS.accuracy}
              formatValue={(v) => `${v.toFixed(1)}%`}
            />
            <LineChart
              title="Precision (%)"
              data={history.map((r) => r.precision * 100)}
              labels={epochs}
              color={CHART_COLORS.precision}
              formatValue={(v) => `${v.toFixed(1)}%`}
            />
            <LineChart
              title="Recall (%)"
              data={history.map((r) => r.recall * 100)}
              labels={epochs}
              color={CHART_COLORS.recall}
              formatValue={(v) => `${v.toFixed(1)}%`}
            />
            <LineChart
              title="F1-Score (%)"
              data={history.map((r) => r.f1_score * 100)}
              labels={epochs}
              color={CHART_COLORS.f1}
              formatValue={(v) => `${v.toFixed(1)}%`}
            />
            <LineChart
              title="Training Loss"
              data={history.map((r) => r.train_loss)}
              labels={epochs}
              color={CHART_COLORS.loss}
              formatValue={fmtLoss}
            />
          </div>

          {/* ── Best epoch summary ── */}
          {bestEpoch && (
            <div className="flex items-start space-x-2 p-3 bg-sky-50 border border-sky-200 rounded-lg text-xs text-sky-900">
              <Award className="w-4 h-4 text-sky-600 flex-shrink-0 mt-0.5" />
              <div className="leading-relaxed">
                <span className="font-bold">Best Epoch: {bestEpoch.epoch}</span>
                <span className="mx-1.5 text-sky-300">|</span>
                Accuracy: <span className="font-semibold">{pct(bestEpoch.accuracy)}</span>
                <span className="mx-1.5 text-sky-300">|</span>
                Precision: <span className="font-semibold">{pct(bestEpoch.precision)}</span>
                <span className="mx-1.5 text-sky-300">|</span>
                Recall: <span className="font-semibold">{pct(bestEpoch.recall)}</span>
                <span className="mx-1.5 text-sky-300">|</span>
                F1-Score: <span className="font-semibold">{pct(bestEpoch.f1_score)}</span>
                <span className="mx-1.5 text-sky-300">|</span>
                Loss: <span className="font-semibold">{bestEpoch.train_loss.toFixed(4)}</span>
              </div>
            </div>
          )}

          {/* ── Confusion matrix ── */}
          {bestEpoch?.confusion_matrix && bestEpoch.confusion_matrix.length > 0 && (
            <div className="space-y-2">
              <h4 className="text-xs font-semibold text-slate-700">Confusion Matrix (Best Epoch {bestEpoch.epoch})</h4>
              <div className="overflow-x-auto">
                <table className="text-xs border border-slate-200">
                  <thead className="bg-slate-50 text-slate-600 font-medium">
                    <tr>
                      <th className="py-2 px-3 border-r border-slate-200 text-left">Predicted ↓ / Actual →</th>
                      {classLabels.map((cls) => (
                        <th key={cls} className="py-2 px-4 text-center capitalize">{cls.replace('_', ' ')}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {bestEpoch.confusion_matrix.map((row, ri) => (
                      <tr key={ri} className="hover:bg-slate-50/60">
                        <td className="py-2 px-3 font-medium text-slate-700 border-r border-slate-200 capitalize">
                          {classLabels[ri]?.replace('_', ' ') ?? `Class ${ri}`}
                        </td>
                        {row.map((cell, ci) => {
                          const isDiag = ri === ci;
                          return (
                            <td
                              key={ci}
                              className={`py-2 px-4 text-center font-mono ${
                                isDiag
                                  ? 'bg-emerald-50 text-emerald-700 font-bold'
                                  : 'text-slate-600'
                              }`}
                            >
                              {cell}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* ── Per-class performance ── */}
          {bestEpoch?.per_class && bestEpoch.per_class.length > 0 && (
            <div className="space-y-2">
              <h4 className="text-xs font-semibold text-slate-700">Per-Class Performance (Best Epoch {bestEpoch.epoch})</h4>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border border-slate-200">
                  <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-3">Class</th>
                      <th className="py-2.5 px-3">Precision</th>
                      <th className="py-2.5 px-3">Recall</th>
                      <th className="py-2.5 px-3">F1-Score</th>
                      <th className="py-2.5 px-3">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {bestEpoch.per_class.map((cls) => (
                      <tr key={cls.class_name} className="hover:bg-slate-50/70">
                        <td className="py-2 px-3 font-bold text-slate-900 capitalize">{cls.class_name.replace('_', ' ')}</td>
                        <td className="py-2 px-3 text-slate-700">{pct(cls.precision)}</td>
                        <td className="py-2 px-3 text-slate-700">{pct(cls.recall)}</td>
                        <td className="py-2 px-3 font-semibold text-slate-900">{pct(cls.f1)}</td>
                        <td className="py-2 px-3 text-slate-500 font-mono">{cls.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
