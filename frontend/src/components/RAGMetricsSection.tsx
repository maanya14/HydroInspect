import React, { useEffect, useState } from 'react';
import { BookOpenCheck, RefreshCw } from 'lucide-react';
import { api } from '../services/api';
import { RAGEvaluationResponse } from '../types';

const METRICS: {
  key: keyof RAGEvaluationResponse['metrics'];
  label: string;
}[] = [
  { key: 'groundedness', label: 'Groundedness' },
  { key: 'citation_accuracy', label: 'Citation Accuracy' },
  { key: 'unsupported_claim_rate', label: 'Unsupported Claim Rate' },
  { key: 'retrieval_recall', label: 'Retrieval Recall' },
];

const RETRIEVAL_METRICS: {
  key: keyof RAGEvaluationResponse['retrieval_benchmark']['metrics'];
  label: string;
}[] = [
  { key: 'precision_at_5', label: 'Precision@5' },
  { key: 'recall_at_5', label: 'Recall@5' },
  { key: 'mrr', label: 'MRR' },
  { key: 'citation_accuracy', label: 'Citation Accuracy' },
];

const formatPercent = (value: number | null) => (
  typeof value === 'number' && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : 'Unavailable'
);

const formatRetrievalMetric = (
  key: keyof RAGEvaluationResponse['retrieval_benchmark']['metrics'],
  value: number,
) => key === 'mrr' ? value.toFixed(3) : formatPercent(value);

const formatVariantMetric = (key: string, value: number) => {
  if (key === 'mrr') return value.toFixed(3);
  if (key === 'retrieval_latency_ms') return `${value.toFixed(2)} ms`;
  return formatPercent(value);
};

export const RAGMetricsSection: React.FC = () => {
  const [evaluation, setEvaluation] = useState<RAGEvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getRAGEvaluation()
      .then(setEvaluation)
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load RAG evaluation metrics.'))
      .finally(() => setLoading(false));
  }, []);

  return (
    <section className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
      <div className="flex items-start gap-3 border-b border-slate-100 pb-3">
        <BookOpenCheck className="w-5 h-5 text-sky-600 mt-0.5" />
        <div>
          <h3 className="text-sm font-bold text-slate-900">F. RAG Metrics</h3>
          <p className="text-[11px] text-slate-500 mt-1">
            Retrieval and answer quality summary.
          </p>
        </div>
      </div>

      {loading && (
        <div className="flex items-center justify-center gap-2 py-6 text-slate-500 text-xs">
          <RefreshCw className="w-4 h-4 animate-spin" />
          <span>Evaluating RAG benchmark…</span>
        </div>
      )}
      {error && !loading && (
        <p role="alert" className="text-xs text-rose-600 py-3 text-center">{error}</p>
      )}
      {!loading && !error && evaluation && (
        <>
          <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
            {METRICS.map(({ key, label }) => (
              <div key={key} className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                <p className="text-[10px] text-slate-500 font-medium">{label}</p>
                <p className="text-lg font-bold text-slate-900 mt-1">
                  {formatPercent(evaluation.metrics[key])}
                </p>
              </div>
            ))}
          </div>
          <div className="space-y-3 border-t border-slate-100 pt-4">
            <div>
              <h4 className="text-xs font-bold text-slate-800">Retrieval Metrics</h4>
            </div>
            <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
              {RETRIEVAL_METRICS.map(({ key, label }) => (
                <div key={key} className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                  <p className="text-[10px] text-slate-500 font-medium">{label}</p>
                  <p className="text-lg font-bold text-slate-900 mt-1">
                    {formatRetrievalMetric(key, evaluation.retrieval_benchmark.metrics[key])}
                  </p>
                </div>
              ))}
            </div>
            <div className="space-y-2 border-t border-slate-100 pt-4">
              <div>
                <h4 className="text-xs font-bold text-slate-800">Retriever Comparison</h4>
              </div>
              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="min-w-full text-left text-[10px]">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Variant</th>
                      <th className="px-3 py-2 font-semibold">Fusion</th>
                      <th className="px-3 py-2 font-semibold">P@5</th>
                      <th className="px-3 py-2 font-semibold">Recall@5</th>
                      <th className="px-3 py-2 font-semibold">MRR</th>
                      <th className="px-3 py-2 font-semibold">Citation</th>
                      <th className="px-3 py-2 font-semibold">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {evaluation.retrieval_variant_benchmark.variants.map((variant) => (
                      <tr key={variant.id} className="text-slate-700">
                        <td className="px-3 py-2 font-semibold">
                          {variant.id} · {variant.name}
                          {variant.id === evaluation.retrieval_variant_benchmark.production_default && (
                            <span className="ml-1 text-sky-700">(current)</span>
                          )}
                        </td>
                        <td className="px-3 py-2">{variant.fusion}</td>
                        <td className="px-3 py-2">{formatVariantMetric('precision_at_5', variant.metrics.precision_at_5)}</td>
                        <td className="px-3 py-2">{formatVariantMetric('recall_at_5', variant.metrics.recall_at_5)}</td>
                        <td className="px-3 py-2">{formatVariantMetric('mrr', variant.metrics.mrr)}</td>
                        <td className="px-3 py-2">{formatVariantMetric('citation_accuracy', variant.metrics.citation_accuracy)}</td>
                        <td className="px-3 py-2">{formatVariantMetric('retrieval_latency_ms', variant.metrics.retrieval_latency_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  );
};
