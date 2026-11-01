import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { ModelExperiment } from '../types';
import {
  Cpu, Award, Database, Layers, CheckCircle2,
  TrendingUp, BarChart3, AlertCircle, Sparkles
} from 'lucide-react';

export const ResearchEvaluationPage: React.FC = () => {
  const [experiments, setExperiments] = useState<ModelExperiment[]>([]);
  const [curriculumData, setCurriculumData] = useState<any>(null);
  const [datasetReg, setDatasetReg] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.getModelExperiments(), api.getCurriculumBenchmark()])
      .then(([expData, currData]) => {
        setExperiments(expData.experiments || []);
        setDatasetReg(expData.dataset_registry || null);
        setCurriculumData(currData);
      })
      .catch((err) => console.error('Failed to load experiments', err))
      .finally(() => setLoading(false));
  }, []);

  const classificationExps = experiments.filter((e) => e.task === 'classification');
  const segmentationExps = experiments.filter((e) => e.task === 'segmentation');
  const detectionExps = experiments.filter((e) => e.task === 'detection');

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold text-slate-900 tracking-tight">Research Evaluation & Model Benchmarks</h2>
        <p className="text-xs text-slate-500 mt-1">
          Empirical experimental comparisons across neural architectures, curriculum learning subsets, and dataset distributions.
        </p>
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
                  <td className="py-2.5 px-3 font-semibold text-emerald-600">{exp.accuracy}%</td>
                  <td className="py-2.5 px-3 text-slate-700">{exp.precision}%</td>
                  <td className="py-2.5 px-3 text-slate-700">{exp.recall}%</td>
                  <td className="py-2.5 px-3 font-semibold text-slate-900">{exp.f1_score}%</td>
                  <td className="py-2.5 px-3 font-mono text-[11px] text-slate-500">{exp.training_time_s}s</td>
                  <td className="py-2.5 px-3 font-mono text-[10px] text-sky-700">{exp.checkpoint_file}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 2. Segmentation Benchmarks Table */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
        <div className="flex items-center justify-between border-b border-slate-100 pb-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900">B. Pixel-Level Segmentation Benchmarks</h3>
            <p className="text-[11px] text-slate-500">Evaluated on DamSegment Curriculum (Easy/Medium Dam Patches)</p>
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
                <th className="py-2.5 px-3">mIoU</th>
                <th className="py-2.5 px-3">Dice Coefficient</th>
                <th className="py-2.5 px-3">Pixel Precision</th>
                <th className="py-2.5 px-3">Pixel Recall</th>
                <th className="py-2.5 px-3">Training Time</th>
                <th className="py-2.5 px-3">Novelty Profile</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {segmentationExps.map((exp, idx) => {
                const isHybrid = exp.architecture === 'hybrid_cracktrnet';
                return (
                  <tr key={idx} className={`hover:bg-slate-50/70 transition ${isHybrid ? 'bg-sky-50/30' : ''}`}>
                    <td className="py-2.5 px-3 font-bold text-slate-900 flex items-center space-x-1.5">
                      {isHybrid && <Award className="w-3.5 h-3.5 text-sky-600" />}
                      <span>{exp.model_name}</span>
                    </td>
                    <td className="py-2.5 px-3 font-bold text-emerald-600">{exp.mIoU}%</td>
                    <td className="py-2.5 px-3 font-semibold text-slate-900">{exp.dice_coefficient}%</td>
                    <td className="py-2.5 px-3 text-slate-700">{exp.pixel_precision}%</td>
                    <td className="py-2.5 px-3 text-slate-700">{exp.pixel_recall}%</td>
                    <td className="py-2.5 px-3 font-mono text-[11px] text-slate-500">{exp.training_time_s}s</td>
                    <td className="py-2.5 px-3">
                      {isHybrid ? (
                        <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-sky-100 text-sky-800">
                          CNN + Transformer MHSA (Paper 1 Novelty)
                        </span>
                      ) : (
                        <span className="text-[11px] text-slate-500">Baseline</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* 3. Detection Benchmarks Table */}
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

      {/* 4. Curriculum Learning Benchmark */}
      {curriculumData && (
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
          <div className="border-b border-slate-100 pb-2">
            <h3 className="text-sm font-bold text-slate-900">D. DamSegment Curriculum Learning Analysis (Paper 5)</h3>
            <p className="text-[11px] text-slate-500">{curriculumData.dataset}</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            {curriculumData.levels?.map((lvl: any, idx: number) => (
              <div key={idx} className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/50 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-bold text-slate-900 text-sm">{lvl.level} Subset</span>
                  <span className="font-mono text-[10px] text-slate-500">{lvl.sample_count} patches</span>
                </div>
                <p className="text-[11px] text-slate-600 leading-tight">{lvl.surface_condition}</p>

                <div className="space-y-1.5 pt-2 border-t border-slate-200/60 font-mono text-[11px]">
                  <div className="flex justify-between">
                    <span className="text-slate-500">Standard U-Net:</span>
                    <span className="font-semibold text-slate-700">{lvl.unet_mIoU}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Attention U-Net:</span>
                    <span className="font-semibold text-slate-700">{lvl.attention_unet_mIoU}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-sky-700 font-bold">HybridCrackTrNet:</span>
                    <span className="font-bold text-sky-700">{lvl.hybrid_cracktrnet_mIoU}%</span>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="p-3 bg-sky-50 border border-sky-200 rounded-lg text-xs text-sky-900 flex items-start space-x-2">
            <Sparkles className="w-4 h-4 text-sky-600 flex-shrink-0 mt-0.5" />
            <p className="leading-relaxed">
              <span className="font-bold">Key Research Finding: </span>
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
