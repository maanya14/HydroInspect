import React, { useEffect, useState } from 'react';
import { AlertCircle, Award, RefreshCw } from 'lucide-react';
import { api } from '../services/api';
import {
  DetectionBenchmarkHistoryPoint,
  DetectionBenchmarkModel,
  DetectionBenchmarkResponse,
} from '../types';
import { LineChart } from './LineChart';

const LOSS_SERIES: {
  key: keyof DetectionBenchmarkHistoryPoint;
  title: string;
  color: string;
}[] = [
  { key: 'train_box_loss', title: 'Training box loss', color: '#0ea5e9' },
  { key: 'validation_box_loss', title: 'Validation box loss', color: '#0284c7' },
  { key: 'train_classification_loss', title: 'Training classification loss', color: '#10b981' },
  { key: 'validation_classification_loss', title: 'Validation classification loss', color: '#059669' },
  { key: 'train_dfl_loss', title: 'Training DFL loss', color: '#f59e0b' },
  { key: 'validation_dfl_loss', title: 'Validation DFL loss', color: '#d97706' },
];

const TEST_METRICS: { key: keyof DetectionBenchmarkModel['test_metrics']; label: string }[] = [
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'map50', label: 'mAP@50' },
  { key: 'map50_95', label: 'mAP@50-95' },
];

const formatMetric = (value: number | null | undefined) => (
  typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : 'Unavailable'
);

const formatDuration = (value: number | null) => {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Unavailable';
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const seconds = value % 60;
  if (hours > 0) return `${hours}h ${minutes}m ${seconds.toFixed(0)}s`;
  if (minutes > 0) return `${minutes}m ${seconds.toFixed(0)}s`;
  return `${seconds.toFixed(1)}s`;
};

const formatInteger = (value: number | null) => (
  typeof value === 'number' && Number.isFinite(value) ? Math.round(value).toLocaleString() : 'Unavailable'
);

const metricCards = [
  { label: 'Precision', metric: 'precision' as const },
  { label: 'Recall', metric: 'recall' as const },
  { label: 'mAP@50', metric: 'map50' as const },
  { label: 'mAP@50-95', metric: 'map50_95' as const },
];

export const DetectionBenchmarkSection: React.FC = () => {
  const [benchmark, setBenchmark] = useState<DetectionBenchmarkResponse | null>(null);
  const [selectedModelId, setSelectedModelId] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [failedPlots, setFailedPlots] = useState<Record<string, boolean>>({});

  useEffect(() => {
    api.getDetectionBenchmark()
      .then((data) => {
        setBenchmark(data);
        const preferred = data.models.find((model) => model.id.includes('yolov8s')) ?? data.models[0];
        setSelectedModelId(preferred?.id ?? '');
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load detection benchmarks.'))
      .finally(() => setLoading(false));
  }, []);

  const selectedModel = benchmark?.models.find((model) => model.id === selectedModelId) ?? benchmark?.models[0];
  const lossCharts = LOSS_SERIES.map((series) => {
    const points = (selectedModel?.history ?? []).flatMap((point) => {
      const value = point[series.key];
      return typeof value === 'number' && Number.isFinite(value)
        ? [{ epoch: point.epoch, value }]
        : [];
    });
    return { ...series, points };
  });
  const availableLossCharts = lossCharts.filter((chart) => chart.points.length > 0);

  const comparisonFinding = () => {
    if (!benchmark?.comparison.comparable) return benchmark?.comparison.reason;
    const dew = benchmark.models.find((model) => (
      `${model.model_name} ${model.architecture}`.toLowerCase().includes('dew')
    ));
    const dewWins: string[] = [];
    const otherWins = new Map<string, string[]>();
    const ties: string[] = [];
    Object.values(benchmark.comparison.winners).forEach((result) => {
      if (result.model_ids.length > 1) {
        ties.push(result.title);
      } else if (dew && result.model_ids[0] === dew.id) {
        dewWins.push(result.title);
      } else {
        const winner = benchmark.models.find((model) => model.id === result.model_ids[0]);
        const name = winner?.model_name ?? 'Other model';
        otherWins.set(name, [...(otherWins.get(name) ?? []), result.title]);
      }
    });
    const findings = [];
    if (dew && dewWins.length === 0) {
      findings.push('YOLO-DEW does not outperform on any listed test metric');
    } else if (dewWins.length > 0) {
      findings.push(`YOLO-DEW leads on ${dewWins.join(', ')}`);
    }
    otherWins.forEach((metrics, modelName) => findings.push(`${modelName} leads on ${metrics.join(', ')}`));
    if (ties.length > 0) findings.push(`Tied on ${ties.join(', ')}`);
    return findings.join(' · ') || 'No comparable test metrics were recorded.';
  };

  return (
    <section className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
        <div>
          <h3 className="text-sm font-bold text-slate-900">C. Object Detection Benchmarks</h3>
          <p className="text-[11px] text-slate-500 mt-1">
            YOLO detector comparisons · primary table values use held-out test metrics
          </p>
        </div>
        {benchmark && benchmark.models.length > 0 && (
          <select
            value={selectedModel?.id ?? ''}
            onChange={(event) => {
              setSelectedModelId(event.target.value);
              setFailedPlots({});
            }}
            className="border border-slate-200 rounded-md px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white focus:outline-none focus:ring-2 focus:ring-sky-300"
            aria-label="Select detection model for metric cards and visualizations"
          >
            {benchmark.models.map((model) => (
              <option key={model.id} value={model.id}>{model.model_name}</option>
            ))}
          </select>
        )}
      </div>

      {loading && (
        <div className="flex items-center justify-center space-x-2 py-8 text-slate-500 text-xs">
          <RefreshCw className="w-4 h-4 animate-spin" />
          <span>Loading detection benchmarks…</span>
        </div>
      )}
      {error && !loading && (
        <p role="alert" className="text-xs text-rose-600 py-4 text-center">{error}</p>
      )}
      {!loading && !error && benchmark && benchmark.models.length === 0 && (
        <p className="text-xs text-slate-500 py-4 text-center">
          {benchmark.message ?? 'No detection experiment records are available.'}
        </p>
      )}

      {!loading && !error && benchmark && selectedModel && (
        <>
          {!benchmark.source_files['experiments_detection_yolov8s.json']?.available && (
            <p className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-3">
              experiments_detection_yolov8s.json is not present. Experiment rows are loaded from {benchmark.experiment_source ?? 'the available experiment registry'}, with held-out metrics and history from their dedicated JSON files.
            </p>
          )}

          <div className="space-y-2">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h4 className="text-xs font-bold text-slate-800">
                {selectedModel.model_name} · Held-out test metrics
              </h4>
              <span className="text-[10px] text-slate-500">
                {selectedModel.test_images ? `${selectedModel.test_images.toLocaleString()} test images` : 'Test-set size unavailable'}
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3">
              {metricCards.map((card) => (
                <div key={card.metric} className="bg-slate-50 p-3 rounded-lg border border-slate-200 text-center">
                  <p className="text-[10px] text-slate-500 font-medium">{card.label}</p>
                  <p className="text-base font-bold text-slate-900 mt-1">
                    {formatMetric(selectedModel.test_metrics[card.metric])}
                  </p>
                </div>
              ))}
              <div className="bg-slate-50 p-3 rounded-lg border border-slate-200 text-center">
                <p className="text-[10px] text-slate-500 font-medium">Training epochs</p>
                <p className="text-base font-bold text-slate-900 mt-1">
                  {selectedModel.training_epochs ?? 'Unavailable'}
                </p>
              </div>
              <div className="bg-slate-50 p-3 rounded-lg border border-slate-200 text-center">
                <p className="text-[10px] text-slate-500 font-medium">Training time</p>
                <p className="text-base font-bold text-slate-900 mt-1">
                  {formatDuration(selectedModel.training_time_s)}
                </p>
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <h4 className="text-xs font-bold text-slate-800">Model comparison</h4>
            <p className="text-[10px] text-slate-500">
              Precision, recall, and mAP columns are held-out test metrics. Validation results are shown separately below.
            </p>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[1050px] text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
                  <tr>
                    <th className="py-2.5 px-3">Model name</th>
                    <th className="py-2.5 px-3">Architecture</th>
                    <th className="py-2.5 px-3">Parameters</th>
                    <th className="py-2.5 px-3">Precision</th>
                    <th className="py-2.5 px-3">Recall</th>
                    <th className="py-2.5 px-3">mAP@50</th>
                    <th className="py-2.5 px-3">mAP@50-95</th>
                    <th className="py-2.5 px-3">Training time</th>
                    <th className="py-2.5 px-3">Checkpoint</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {benchmark.models.map((model) => (
                    <tr key={model.id} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-3 font-bold text-slate-900">{model.model_name}</td>
                      <td className="py-2.5 px-3 text-slate-700">{model.architecture || 'Unavailable'}</td>
                      <td className="py-2.5 px-3 font-mono text-slate-700" title={model.parameter_message ?? undefined}>
                        {formatInteger(model.parameters)}
                      </td>
                      {TEST_METRICS.map(({ key }) => {
                        const isWinner = benchmark.comparison.comparable
                          && benchmark.comparison.winners[key]?.model_ids.includes(model.id);
                        return (
                          <td key={key} className={`py-2.5 px-3 ${isWinner ? 'font-bold text-emerald-700 bg-emerald-50/60' : 'text-slate-700'}`}>
                            <span className="inline-flex items-center gap-1">
                              {formatMetric(model.test_metrics[key])}
                              {isWinner && <Award className="w-3.5 h-3.5" aria-label="Best on matched test split" />}
                            </span>
                          </td>
                        );
                      })}
                      <td className="py-2.5 px-3 font-mono text-[11px] text-slate-600">{formatDuration(model.training_time_s)}</td>
                      <td className="py-2.5 px-3">
                        <span className={model.checkpoint_available ? 'text-emerald-700 font-semibold' : 'text-rose-600 font-semibold'}>
                          {model.checkpoint_available ? 'Available' : 'Unavailable'}
                        </span>
                        <span className="block font-mono text-[10px] text-slate-500">
                          {model.checkpoint_file ?? 'No checkpoint path recorded'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="space-y-2">
            <h4 className="text-xs font-bold text-slate-800">Validation metrics · best validation epoch</h4>
            <p className="text-[10px] text-slate-500">
              Validation data is checkpoint-selection evidence and is not mixed with held-out test results.
            </p>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[700px] text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
                  <tr>
                    <th className="py-2 px-3">Model</th>
                    <th className="py-2 px-3">Best validation epoch</th>
                    <th className="py-2 px-3">Precision</th>
                    <th className="py-2 px-3">Recall</th>
                    <th className="py-2 px-3">mAP@50</th>
                    <th className="py-2 px-3">mAP@50-95</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {benchmark.models.map((model) => (
                    <tr key={model.id}>
                      <td className="py-2 px-3 font-semibold text-slate-900">{model.model_name}</td>
                      <td className="py-2 px-3 text-slate-700">{model.validation_epoch ?? 'Unavailable'}</td>
                      <td className="py-2 px-3 text-slate-700">{formatMetric(model.validation_metrics?.precision)}</td>
                      <td className="py-2 px-3 text-slate-700">{formatMetric(model.validation_metrics?.recall)}</td>
                      <td className="py-2 px-3 text-slate-700">{formatMetric(model.validation_metrics?.map50)}</td>
                      <td className="py-2 px-3 text-slate-700">{formatMetric(model.validation_metrics?.map50_95)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="p-3 bg-sky-50 border border-sky-200 rounded-lg text-xs text-sky-900 flex items-start gap-2">
            <AlertCircle className="w-4 h-4 text-sky-600 flex-shrink-0 mt-0.5" />
            <p className="leading-relaxed">
              <span className="font-bold">Model comparison finding: </span>
              {comparisonFinding() ?? 'No matched test comparison is available.'}
            </p>
          </div>

          <div className="space-y-3">
            <div>
              <h4 className="text-xs font-bold text-slate-800">Saved evaluation visualizations</h4>
              <p className="text-[10px] text-slate-500 mt-1">
                Existing result images are served from the detection run directory; missing plots are not regenerated.
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-3">
              {Object.entries(selectedModel.visualizations).map(([id, visualization]) => (
                <figure key={id} className="border border-slate-200 rounded-lg p-3 space-y-2 min-w-0">
                  <figcaption className="text-xs font-semibold text-slate-700">{visualization.title}</figcaption>
                  {visualization.available && visualization.url && !failedPlots[`${selectedModel.id}-${id}`] ? (
                    <img
                      src={visualization.url}
                      alt={`${selectedModel.model_name} ${visualization.title}`}
                      className="w-full h-auto rounded border border-slate-100"
                      onError={() => setFailedPlots((current) => ({ ...current, [`${selectedModel.id}-${id}`]: true }))}
                    />
                  ) : (
                    <p className="min-h-20 flex items-center justify-center text-center text-[11px] text-slate-500 bg-slate-50 rounded p-3">
                      {visualization.message ?? 'Saved visualization unavailable.'}
                    </p>
                  )}
                </figure>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            <div>
              <h4 className="text-xs font-bold text-slate-800">Training and validation loss curves</h4>
              <p className="text-[10px] text-slate-500 mt-1">
                Curves are drawn from the recorded per-epoch history JSON, not synthetic values.
              </p>
            </div>
            {availableLossCharts.length > 0 ? (
              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
                {availableLossCharts.map((chart) => (
                  <div key={chart.key} className="border border-slate-200 rounded-lg p-3">
                    <LineChart
                      title={chart.title}
                      data={chart.points.map((point) => point.value)}
                      labels={chart.points.map((point) => point.epoch)}
                      color={chart.color}
                      formatValue={(value) => value.toFixed(3)}
                    />
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500 bg-slate-50 border border-slate-200 rounded-lg p-4 text-center">
                Training and validation loss curves are unavailable because no epoch loss history was recorded for this model.
              </p>
            )}
          </div>
        </>
      )}
    </section>
  );
};
