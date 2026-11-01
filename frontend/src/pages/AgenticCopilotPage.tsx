import React, { useState } from 'react';
import { api } from '../services/api';
import { AgentResponse, ToolAuditItem } from '../types';
import {
  Bot, Send, CheckCircle2, AlertTriangle, FileText,
  Activity, ShieldAlert, BookOpen, Clock, ArrowRight, Sparkles
} from 'lucide-react';

interface AgenticCopilotPageProps {
  onNavigateToReport: (inspectionId: number) => void;
}

export const AgenticCopilotPage: React.FC<AgenticCopilotPageProps> = ({ onNavigateToReport }) => {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [agentResponse, setAgentResponse] = useState<AgentResponse | null>(null);

  const handleRunAgent = async (promptQuery?: string) => {
    const q = promptQuery || query;
    if (!q.trim()) return;

    setLoading(true);
    try {
      const res = await api.queryAgent(q, 1, 2, 2);
      setAgentResponse(res);
    } catch (err: any) {
      alert(`Copilot workflow failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const sampleWorkflows = [
    {
      title: 'Analyze Spillway Section 2 & Explain Flag',
      q: 'Analyze Spillway Section 2 and explain why it was flagged in recent inspection',
    },
    {
      title: 'Longitudinal Comparison & CWC Guidelines',
      q: 'Compare Bhakra Dam Spillway with baseline and retrieve CWC repair guidelines for crack widening',
    },
    {
      title: 'Foundation Gallery Seepage Audit',
      q: 'Audit Foundation Drainage Gallery Level-3 records and check instrumentation guidelines',
    },
  ];

  const getToolIcon = (name: string) => {
    switch (name) {
      case 'detect_defects':
      case 'segment_defect':
        return ShieldAlert;
      case 'measure_defect':
        return Activity;
      case 'compare_inspections':
        return Activity;
      case 'search_guidelines':
        return BookOpen;
      case 'generate_report':
        return FileText;
      default:
        return CheckCircle2;
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold text-slate-900 tracking-tight">Agentic Inspection Copilot</h2>
        <p className="text-xs text-slate-500 mt-1">
          Autonomous multi-tool orchestrator executing 8 deterministic inspection tools to synthesize visual evidence, history, and CWC statutory standards.
        </p>
      </div>

      {/* Query Bar & Presets */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
        <div>
          <p className="text-xs font-semibold text-slate-700 mb-2">Preset Autonomous Engineering Workflows:</p>
          <div className="flex flex-wrap gap-2">
            {sampleWorkflows.map((item, idx) => (
              <button
                key={idx}
                onClick={() => {
                  setQuery(item.q);
                  handleRunAgent(item.q);
                }}
                className="px-3 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-sky-50 hover:border-sky-300 text-xs font-medium text-slate-700 transition flex items-center space-x-1.5"
              >
                <Sparkles className="w-3.5 h-3.5 text-sky-600" />
                <span>{item.title}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center space-x-2">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleRunAgent()}
            placeholder="Instruct the copilot: e.g. 'Analyze Spillway Section 2 and explain why it was flagged'..."
            className="flex-1 px-3.5 py-2.5 border border-slate-300 rounded-lg text-xs focus:outline-none focus:ring-1 focus:ring-sky-500"
          />
          <button
            onClick={() => handleRunAgent()}
            disabled={loading || !query.trim()}
            className={`px-5 py-2.5 rounded-lg text-xs font-semibold text-white shadow-sm transition flex items-center space-x-1.5 ${
              loading || !query.trim() ? 'bg-slate-400 cursor-not-allowed' : 'bg-slate-900 hover:bg-slate-800'
            }`}
          >
            {loading ? (
              <span>Orchestrating...</span>
            ) : (
              <>
                <span>Execute Workflow</span>
                <ArrowRight className="w-4 h-4" />
              </>
            )}
          </button>
        </div>
      </div>

      {/* Main Execution View: Tool Audit Trail + Synthesized Response */}
      {agentResponse && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left Column: Tool Audit Trail */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4 lg:col-span-1">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h3 className="text-xs font-bold text-slate-900 uppercase tracking-wider flex items-center space-x-1.5">
                <Clock className="w-4 h-4 text-sky-600" />
                <span>Tool Execution Audit Trail</span>
              </h3>
              <span className="text-[11px] font-mono text-slate-400">
                {agentResponse.execution_time_seconds}s
              </span>
            </div>

            <div className="space-y-3">
              {agentResponse.audit_trail.map((tool, idx) => {
                const Icon = getToolIcon(tool.tool_name);
                return (
                  <div key={idx} className="p-3 rounded-lg border border-slate-200 bg-slate-50/60 space-y-1 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-bold text-sky-700 flex items-center space-x-1.5">
                        <Icon className="w-3.5 h-3.5" />
                        <span>{tool.tool_name}()</span>
                      </span>
                      <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-emerald-100 text-emerald-800">
                        {tool.status}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-600 leading-tight">
                      {tool.output_summary}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right Column: Structured Evidence Synthesis */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-6 lg:col-span-2 space-y-6">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div>
                <h3 className="text-sm font-bold text-slate-900">
                  Evidence-Grounded Inspection Decision Support
                </h3>
                <p className="text-xs text-slate-500">
                  Component: {agentResponse.structured_response.component_analyzed}
                </p>
              </div>

              {agentResponse.report_generation_available && (
                <button
                  onClick={() => onNavigateToReport(2)}
                  className="px-3.5 py-2 bg-sky-600 hover:bg-sky-700 text-white font-semibold rounded-lg text-xs shadow-sm transition flex items-center space-x-1.5"
                >
                  <FileText className="w-3.5 h-3.5" />
                  <span>Generate Official PDF Report</span>
                </button>
              )}
            </div>

            {/* 1. Visual Observations */}
            <div className="space-y-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                <ShieldAlert className="w-4 h-4 text-rose-600" />
                <span>1. Multi-Stage AI Visual Observations</span>
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-700 list-disc list-inside bg-slate-50 p-3 rounded-lg border border-slate-100">
                {agentResponse.structured_response.visual_observations.map((obs, idx) => (
                  <li key={idx} className="leading-relaxed">{obs}</li>
                ))}
              </ul>
            </div>

            {/* 2. Historical & Longitudinal Evidence */}
            <div className="space-y-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                <Activity className="w-4 h-4 text-emerald-600" />
                <span>2. Historical & Longitudinal Change Evidence</span>
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-700 list-disc list-inside bg-slate-50 p-3 rounded-lg border border-slate-100">
                {agentResponse.structured_response.historical_evidence.map((hist, idx) => (
                  <li key={idx} className="leading-relaxed">{hist}</li>
                ))}
              </ul>
            </div>

            {/* 3. Authoritative Regulatory Guidance */}
            <div className="space-y-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                <BookOpen className="w-4 h-4 text-indigo-600" />
                <span>3. Authoritative CWC & DRIP Technical Guidance</span>
              </h4>
              <div className="space-y-2">
                {agentResponse.structured_response.regulatory_guidance.map((guid, idx) => (
                  <div key={idx} className="p-3 bg-indigo-50/50 rounded-lg border border-indigo-100 text-xs text-indigo-950 leading-relaxed">
                    {guid}
                  </div>
                ))}
              </div>

              {/* Citations list */}
              {agentResponse.structured_response.citations.length > 0 && (
                <div className="pt-1">
                  <p className="text-[11px] font-semibold text-slate-600 mb-1">Preserved Citations:</p>
                  <div className="flex flex-wrap gap-1.5">
                    {agentResponse.structured_response.citations.map((c, idx) => (
                      <span key={idx} className="text-[10px] font-mono bg-slate-100 text-slate-700 px-2 py-0.5 rounded border border-slate-200">
                        {c}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* 4. Suggested Actionable Follow-Up */}
            <div className="space-y-2">
              <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                <CheckCircle2 className="w-4 h-4 text-amber-600" />
                <span>4. Suggested Engineering Follow-Up (Human Verification Required)</span>
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-700 list-decimal list-inside bg-amber-50/40 p-3 rounded-lg border border-amber-100">
                {agentResponse.structured_response.suggested_actions.map((act, idx) => (
                  <li key={idx} className="leading-relaxed">{act}</li>
                ))}
              </ul>
            </div>

            {/* 5. Safety Boundary Disclaimer */}
            <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 flex items-start space-x-2">
              <AlertTriangle className="w-4 h-4 text-rose-600 flex-shrink-0 mt-0.5" />
              <p className="leading-relaxed font-medium">
                {agentResponse.structured_response.statutory_safety_disclaimer}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
