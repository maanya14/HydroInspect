import React, { useEffect, useState } from 'react';
import { AlertCircle, BookOpenCheck, RefreshCw } from 'lucide-react';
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
            Curated dam-safety questions evaluated against labeled relevant guideline sections.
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
                <p className="text-[10px] text-slate-500 mt-1 leading-relaxed">
                  {evaluation.methodology[key]}
                </p>
              </div>
            ))}
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500">
            <span>
              {evaluation.dataset_name} v{evaluation.dataset_version}
              {' · '}{evaluation.sample_count} queries
              {' · '}Recall@{evaluation.retrieval_top_k}
              {' · '}{evaluation.knowledge_base_sections} sections
              {' · '}{evaluation.knowledge_base_chunks} indexed chunks
            </span>
          </div>
          <div className="space-y-3 border-t border-slate-100 pt-4">
            <div>
              <h4 className="text-xs font-bold text-slate-800">TC Retrieval Benchmark · Current index</h4>
              <p className="text-[10px] text-slate-500 mt-1">
                {evaluation.retrieval_benchmark.dataset_name} v{evaluation.retrieval_benchmark.dataset_version}
                {' · '}{evaluation.retrieval_benchmark.case_ids.join(', ')}
              </p>
            </div>
            <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
              {RETRIEVAL_METRICS.map(({ key, label }) => (
                <div key={key} className="bg-slate-50 p-3 rounded-lg border border-slate-200">
                  <p className="text-[10px] text-slate-500 font-medium">{label}</p>
                  <p className="text-lg font-bold text-slate-900 mt-1">
                    {formatRetrievalMetric(key, evaluation.retrieval_benchmark.metrics[key])}
                  </p>
                  <p className="text-[10px] text-slate-500 mt-1 leading-relaxed">
                    {evaluation.retrieval_benchmark.methodology[key]}
                  </p>
                </div>
              ))}
            </div>
            {evaluation.retrieval_benchmark.unavailable_cases.map((testCase) => (
              <p key={testCase.id} className="text-[10px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2.5">
                {testCase.id} excluded: {testCase.reason}
              </p>
            ))}
          </div>
          <p className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-[11px] text-amber-900">
            <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
            Groundedness is a transparent lexical-overlap proxy, not semantic entailment. Treat these benchmark scores as a screening measure, not a substitute for expert review.
          </p>
        </>
      )}
    </section>
  );
};
