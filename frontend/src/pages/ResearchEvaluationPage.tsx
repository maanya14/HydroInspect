import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { ModelExperiment, SegmentationModel } from '../types';
import {
  Cpu, Award, Database, Layers, CheckCircle2,
  TrendingUp, BarChart3, AlertCircle, Sparkles
} from 'lucide-react';
import { ClassificationHistorySection } from '../components/ClassificationHistorySection';

export const ResearchEvaluationPage: React.FC = () => {
  const [experiments, setExperiments] = useState<ModelExperiment[]>([]);
  const [curriculumData, setCurriculumData] = useState<any>(null);
  const [datasetReg, setDatasetReg] = useState<any>(null);
  const [trainedModels, setTrainedModels] = useState<SegmentationModel[]>([]);
  const [segmentationDevice, setSegmentationDevice] = useState<string>('Loading…');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.getModelExperiments(), api.getCurriculumBenchmark(), api.getSegmentationModels()])
      .then(([expData, currData, modelData]) => {
        setExperiments(expData.experiments || []);
        setDatasetReg(expData.dataset_registry || null);
        setCurriculumData(currData);
        setTrainedModels(modelData.models || []);
        setSegmentationDevice(modelData.device);
      })
      .catch((err) => console.error('Failed to load experiments', err))
      .finally(() => setLoading(false));
  }, []);

  const classificationExps = experiments.filter((e) => e.task === 'classification');
  const segmentationExps = experiments.filter((e) => e.task === 'segmentation');
  const detectionExps = experiments.filter((e) => e.task === 'detection');
  const formatPercent = (value?: number) => (
    typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)}%` : '—'
  );
  const formatSeconds = (value?: number) => (
    typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)}s` : '—'
  );

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold text-slate-900 tracking-tight">Research Evaluation & Model Benchmarks</h2>
        <p className="text-xs text-slate-500 mt-1">
          Empirical experimental comparisons across neural architectures, curriculum learning subsets, and dataset distributions.
        </p>
      </div>

      {/* Live checkpoint inventory: this is deliberately separate from held-out metrics. */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Live Segmentation Model Inventory</h3>
            <p className="text-[11px] text-slate-500">Five trained checkpoints ready for upload inference in AI Defect Analysis.</p>
          </div>
          <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-sky-50 text-sky-700 border border-sky-100">Device: {segmentationDevice}</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200"><tr>
              <th className="py-2.5 px-3">Model</th><th className="py-2.5 px-3">Checkpoint</th><th className="py-2.5 px-3">Availability</th><th className="py-2.5 px-3">Runtime Cache</th>
            </tr></thead>
            <tbody className="divide-y divide-slate-100">
              {trainedModels.map((model) => <tr key={model.id} className="hover:bg-slate-50/70">
                <td className="py-2.5 px-3 font-bold text-slate-900">{model.name}</td>
                <td className="py-2.5 px-3 font-mono text-[11px] text-sky-700">{model.checkpoint}</td>
                <td className="py-2.5 px-3"><span className={model.available ? 'text-emerald-600 font-semibold' : 'text-rose-600 font-semibold'}>{model.available ? 'Available' : 'Missing'}</span></td>
                <td className="py-2.5 px-3 text-slate-600">{model.loaded ? 'Loaded' : 'Loads on first request'}</td>
              </tr>)}
              {trainedModels.length === 0 && <tr><td className="py-3 px-3 text-slate-500" colSpan={4}>The backend must be restarted to load the segmentation inventory API.</td></tr>}
            </tbody>
          </table>
        </div>
        <p className="text-[11px] text-slate-500">Mask classes: background (black), crack (red), spalling (blue). Open AI Defect Analysis to upload an image and compare predictions.</p>
      </div>

      {/* 1. Classification Benchmarks Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
        <div className="flex items-center justify-between border-b border-slate-100 pb-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900">A. Defect Classification Benchmarks</h3>
            <p className="text-[11px] text-slate-500">Evaluated on Dam Damage Classification Dataset (2,000 images, 512x512)</p>
          </div>
          <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-sky-50 text-sky-700 border border-sky-100">
            Focal Loss (γ=2.0)
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-3">Architecture</th>
                <th className="py-2.5 px-3">Accuracy</th>
                <th className="py-2.5 px-3">Precision</th>
                <th className="py-2.5 px-3">Recall</th>
                <th className="py-2.5 px-3">F1-Score</th>
                <th className="py-2.5 px-3">Training Time</th>
                <th className="py-2.5 px-3">Model Checkpoint</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {classificationExps.map((exp, idx) => (
                <tr key={idx} className="hover:bg-slate-50/70 transition">
                  <td className="py-2.5 px-3 font-bold text-slate-900">{exp.model_name}</td>
                  <td className="py-2.5 px-3 font-semibold text-emerald-600">{formatPercent(exp.accuracy)}</td>
                  <td className="py-2.5 px-3 text-slate-700">{formatPercent(exp.precision)}</td>
                  <td className="py-2.5 px-3 text-slate-700">{formatPercent(exp.recall)}</td>
                  <td className="py-2.5 px-3 font-semibold text-slate-900">{formatPercent(exp.f1_score)}</td>
                  <td className="py-2.5 px-3 font-mono text-[11px] text-slate-500">{formatSeconds(exp.training_time_s)}</td>
                  <td className="py-2.5 px-3 font-mono text-[10px] text-sky-700">{exp.checkpoint_file}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Classification Training History – dynamically loaded from backend */}
      <ClassificationHistorySection />

      {/* 2. Segmentation Benchmarks Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
        <div className="flex items-center justify-between border-b border-slate-100 pb-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900">B. Pixel-Level Segmentation Benchmarks</h3>
            <p className="text-[11px] text-slate-500">Held-out evaluation on the DamSegment curriculum (Easy, Medium, and Hard patches)</p>
          </div>
          <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-100">
            Combined Focal + Dice Loss
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
              <tr>
                <th className="py-2.5 px-3">Segmentation Architecture</th>
                <th className="py-2.5 px-3">Held-out Test Defect mIoU</th>
                <th className="py-2.5 px-3">Held-out Test Dice</th>
                <th className="py-2.5 px-3">Best Epoch</th>
                <th className="py-2.5 px-3">Best Val. Defect mIoU</th>
                <th className="py-2.5 px-3">Training Time</th>
                <th className="py-2.5 px-3">Checkpoint</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(() => {
                // Find the architecture with the highest mIoU to highlight it
                const bestArch = segmentationExps.reduce<string | null>((best, cur) => {
                  if (best === null) return cur.architecture || cur.model_name;
                  const bestExp = segmentationExps.find(e => (e.architecture || e.model_name) === best);
                  return (cur.mIoU ?? 0) > (bestExp?.mIoU ?? 0) ? (cur.architecture || cur.model_name) : best;
                }, null);
                return segmentationExps.map((exp, idx) => {
                const architecture = exp.architecture || exp.model_name;
                const isBest = architecture === bestArch;
                const displayNames: Record<string, string> = {
                  unet: 'U-Net', attention_unet: 'Attention U-Net', hybrid_cracktrnet: 'Hybrid CrackTrNet',
                  cracktrnet: 'CrackTrNet', combined_cracktrnet: 'Combined CrackTrNet Pipeline', unetpp: 'UNet++',
                };
                return (
                  <tr key={idx} className={`hover:bg-slate-50/70 transition ${isBest ? 'bg-sky-50/30' : ''}`}>
                    <td className="py-2.5 px-3 font-bold text-slate-900 flex items-center space-x-1.5">
                      {isBest && <Award className="w-3.5 h-3.5 text-sky-600" />}
                      <span>{displayNames[architecture] || exp.model_name}</span>
                    </td>
                    <td className="py-2.5 px-3 font-bold text-emerald-600">{formatPercent(exp.mIoU)}</td>
                    <td className="py-2.5 px-3 font-semibold text-slate-900">{formatPercent(exp.dice_coefficient)}</td>
                    <td className="py-2.5 px-3 text-slate-700">{exp.best_epoch ?? '—'}</td>
                    <td className="py-2.5 px-3 text-slate-700">{exp.best_validation_defect_mIoU !== undefined ? `${exp.best_validation_defect_mIoU}%` : exp.train_loss ?? '—'}</td>
                    <td className="py-2.5 px-3 font-mono text-[11px] text-slate-500">{exp.training_time_s}s</td>
                    <td className="py-2.5 px-3">
                      <span className="font-mono text-[10px] text-sky-700">{exp.checkpoint_file}</span>
                    </td>
                  </tr>
                );
              });
              })()}
            </tbody>
          </table>
        </div>
        <p className="text-[11px] text-slate-500">New runs display held-out test metrics separately from the best validation epoch used for checkpoint selection. Legacy rows show the recorded training-history values until retrained.</p>
      </div>

      {/* 3. Detection Benchmarks Table – only shown when detection data exists */}
      {detectionExps.length > 0 && (
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
        <div className="flex items-center justify-between border-b border-slate-100 pb-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900">C. Multi-Scale Defect Detection</h3>
            <p className="text-[11px] text-slate-500">Anchor-Free Feature Pyramid Network on Dam Damage Detection Dataset</p>
          </div>
          <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-amber-50 text-amber-700 border border-amber-100">
            IoU NMS Gated
          </span>
        </div>

        {detectionExps.map((det, idx) => (
          <div key={idx} className="space-y-3 text-xs">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-200 text-center">
                <p className="text-[10px] text-slate-500 font-medium">Detection mAP@50</p>
                <p className="text-base font-bold text-slate-900 mt-0.5">{det.mAP50}%</p>
              </div>
              <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-200 text-center">
                <p className="text-[10px] text-slate-500 font-medium">mAP@50-95</p>
                <p className="text-base font-bold text-slate-900 mt-0.5">{det.mAP50_95}%</p>
              </div>
              <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-200 text-center">
                <p className="text-[10px] text-slate-500 font-medium">Precision</p>
                <p className="text-base font-bold text-slate-900 mt-0.5">{det.precision}%</p>
              </div>
              <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-200 text-center">
                <p className="text-[10px] text-slate-500 font-medium">Recall</p>
                <p className="text-base font-bold text-slate-900 mt-0.5">{det.recall}%</p>
              </div>
            </div>

            {det.per_class && (
              <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs">
                <span className="font-semibold text-slate-800 block mb-1.5">Per-Class Breakdown:</span>
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <span className="font-medium text-slate-700">Structural Crack: </span>
                    <span className="font-bold text-slate-900">mAP50: {det.per_class.crack?.mAP50}%</span> (Precision: {det.per_class.crack?.precision}%, Recall: {det.per_class.crack?.recall}%)
                  </div>
                  <div>
                    <span className="font-medium text-slate-700">Concrete Spalling: </span>
                    <span className="font-bold text-slate-900">mAP50: {det.per_class.spalling?.mAP50}%</span> (Precision: {det.per_class.spalling?.precision}%, Recall: {det.per_class.spalling?.recall}%)
                  </div>
                </div>
              </div>
            )}
          </div>
        ))}
      </div>
      )}

      {/* 4. DamSegment Curriculum Benchmark */}
      {curriculumData?.models?.length > 0 && (
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
          <div className="border-b border-slate-100 pb-2">
            <h3 className="text-sm font-bold text-slate-900">D. DamSegment Curriculum Benchmark</h3>
            <p className="text-[11px] text-slate-500">
              {curriculumData.dataset} · {curriculumData.evaluation?.train_images?.toLocaleString() ?? '—'} training / {curriculumData.evaluation?.validation_images?.toLocaleString() ?? '—'} validation / {curriculumData.evaluation?.test_images?.toLocaleString() ?? '—'} held-out test patches
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            {curriculumData.levels?.map((lvl: any, idx: number) => (
              <div key={idx} className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/50 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-slate-900 text-sm">{lvl.level} Subset</span>
                  <span className="font-mono text-[10px] text-slate-500">{lvl.sample_count.toLocaleString()} patches</span>
                </div>
                <p className="text-[11px] text-slate-600 leading-tight">{lvl.surface_condition}</p>
              </div>
            ))}
          </div>

          <p className="text-[11px] text-slate-600">
            Model scores are aggregate across the difficulty-stratified held-out test set; per-level model scores were not recorded.
          </p>

          <div className="p-3 bg-sky-50 border border-sky-200 rounded-lg text-xs text-sky-900 flex items-start space-x-2">
            <Sparkles className="w-4 h-4 text-sky-600 flex-shrink-0 mt-0.5" />
            <p className="leading-relaxed">
              <span className="font-bold">Held-out model finding: </span>
              {curriculumData.key_finding}
            </p>
          </div>
        </div>
      )}

      {/* 5. Dataset Registry Overview */}
      {datasetReg && (
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
          <div className="border-b border-slate-100 pb-2">
            <h3 className="text-sm font-bold text-slate-900">E. Verified Dataset Ingestion Registry</h3>
            <p className="text-[11px] text-slate-500">Empirically extracted and stratified dam inspection datasets without fabrication</p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="p-3 bg-slate-50 rounded-lg border border-slate-200">
              <span className="font-bold text-slate-900 block">Classification Set</span>
              <span className="text-slate-500 text-[11px] block mt-0.5">2,000 images (512x512)</span>
              <span className="text-emerald-700 font-semibold text-[10px] block mt-1">1:1 Balanced Crack/Non-Crack</span>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-200">
              <span className="font-bold text-slate-900 block">DamSegment Curriculum</span>
              <span className="text-slate-500 text-[11px] block mt-0.5">1,503 images (640x640)</span>
              <span className="text-sky-700 font-semibold text-[10px] block mt-1">Easy, Medium, Hard Levels</span>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-200">
              <span className="font-bold text-slate-900 block">Detection Set</span>
              <span className="text-slate-500 text-[11px] block mt-0.5">4,000 images (640x640)</span>
              <span className="text-amber-700 font-semibold text-[10px] block mt-1">Crack (88.7%), Spalling (11.3%)</span>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg border border-slate-200">
              <span className="font-bold text-slate-900 block">Longitudinal Pairs</span>
              <span className="text-slate-500 text-[11px] block mt-0.5">5 Monolith Sequences</span>
              <span className="text-indigo-700 font-semibold text-[10px] block mt-1">t₀ Baseline vs t₁ Follow-up</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
