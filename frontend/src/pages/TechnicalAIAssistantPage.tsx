import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { RAGResponse, CitationItem } from '../types';
import {
  BookOpen, Search, ShieldCheck, AlertCircle, Bookmark,
  Layers, ExternalLink, Sparkles, Send, FileText, CheckCircle2
} from 'lucide-react';

export const TechnicalAIAssistantPage: React.FC = () => {
  const [query, setQuery] = useState('');
  const [defectType, setDefectType] = useState('crack');
  const [componentType, setComponentType] = useState('Spillway');
  const [loading, setLoading] = useState(false);
  const [ragResult, setRagResult] = useState<RAGResponse | null>(null);
  const [guidelinesList, setGuidelinesList] = useState<any[]>([]);
  const [activeTab, setActiveTab] = useState<'chat' | 'library'>('chat');

  useEffect(() => {
    api.getGuidelines()
      .then(setGuidelinesList)
      .catch((err) => console.error('Failed to load guidelines list', err));
  }, []);

  const handleSearch = async (searchQuery?: string) => {
    const q = searchQuery || query;
    if (!q.trim()) return;

    setLoading(true);
    try {
      const res = await api.queryRAG(q, defectType, componentType);
      setRagResult(res);
    } catch (err: any) {
      alert(`RAG query failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const sampleQueries = [
    {
      label: 'Severity Criteria (>2.0mm)',
      q: 'What are the severity criteria and monitoring actions for cracks wider than 2.0 mm on concrete dam spillways?',
      defect: 'crack',
      comp: 'Spillway',
    },
    {
      label: 'Spillway Chute Spalling & Cavitation',
      q: 'Which technical guidelines specify repair thresholds for spillway chute invert spalling and cavitation?',
      defect: 'spalling',
      comp: 'Spillway',
    },
    {
      label: 'Crackmeter & Joint Instrumentation',
      q: 'What are the CWC recommendations for vibrating wire crackmeters across monolith contraction joints?',
      defect: 'crack',
      comp: 'Gallery',
    },
    {
      label: 'Pre vs Post-Monsoon Inspections',
      q: 'What are the statutory mandates for pre-monsoon and post-monsoon visual dam inspections under CWC?',
      defect: 'crack',
      comp: 'Crest',
    },
  ];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight">RAG Technical Assistant & Guidelines Library</h2>
          <p className="text-xs text-slate-500 mt-1">
            Authoritative, domain-grounded inspection decision-support powered by official Central Water Commission (CWC) and DRIP standards.
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-white text-xs">
          <button
            onClick={() => setActiveTab('chat')}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTab === 'chat' ? 'bg-sky-50 text-sky-700 font-semibold' : 'text-slate-600'
            }`}
          >
            Assistant Query
          </button>
          <button
            onClick={() => setActiveTab('library')}
            className={`px-3 py-1.5 rounded-md font-medium transition ${
              activeTab === 'library' ? 'bg-sky-50 text-sky-700 font-semibold' : 'text-slate-600'
            }`}
          >
            Statutory Guidelines ({guidelinesList.length} Manuals)
          </button>
        </div>
      </div>

      {activeTab === 'chat' ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left Column: Query Console & Suggested Prompts */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4 lg:col-span-1">
            <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5 border-b border-slate-100 pb-2">
              <Search className="w-4 h-4 text-sky-600" />
              <span>Grounded Query Console</span>
            </h3>

            {/* Quick Prompt Chips */}
            <div>
              <p className="text-[11px] font-semibold text-slate-600 mb-2">Curated Dam Inspection Inquiries:</p>
              <div className="space-y-2">
                {sampleQueries.map((item, idx) => (
                  <button
                    key={idx}
                    onClick={() => {
                      setQuery(item.q);
                      setDefectType(item.defect);
                      setComponentType(item.comp);
                      handleSearch(item.q);
                    }}
                    className="w-full text-left p-2.5 rounded-lg border border-slate-200 hover:border-sky-400 hover:bg-sky-50/50 text-xs text-slate-700 transition block"
                  >
                    <span className="font-semibold text-slate-900 block">{item.label}</span>
                    <span className="text-[11px] text-slate-500 truncate block mt-0.5">{item.q}</span>
                  </button>
                ))}
              </div>
            </div>

            {/* Filters */}
            <div className="grid grid-cols-2 gap-2 text-xs pt-2 border-t border-slate-100">
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Defect Focus</label>
                <select
                  value={defectType}
                  onChange={(e) => setDefectType(e.target.value)}
                  className="w-full px-2 py-1.5 border border-slate-300 rounded text-xs bg-white"
                >
                  <option value="crack">Crack / Fracture</option>
                  <option value="spalling">Spalling / Delamination</option>
                  <option value="seepage">Seepage / Leaching</option>
                </select>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Component</label>
                <select
                  value={componentType}
                  onChange={(e) => setComponentType(e.target.value)}
                  className="w-full px-2 py-1.5 border border-slate-300 rounded text-xs bg-white"
                >
                  <option value="Spillway">Spillway Chute</option>
                  <option value="Gallery">Drainage Gallery</option>
                  <option value="Crest">Dam Crest</option>
                  <option value="Face">Downstream Face</option>
                </select>
              </div>
            </div>

            {/* Query Input */}
            <div className="space-y-2 pt-2">
              <textarea
                rows={3}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask any technical guideline question regarding concrete dam defects, severity, or CWC/DRIP protocols..."
                className="w-full p-2.5 border border-slate-300 rounded-lg text-xs focus:outline-none focus:ring-1 focus:ring-sky-500"
              />
              <button
                onClick={() => handleSearch()}
                disabled={loading || !query.trim()}
                className={`w-full py-2.5 rounded-lg text-xs font-semibold text-white shadow-sm transition flex items-center justify-center space-x-2 ${
                  loading || !query.trim() ? 'bg-slate-400 cursor-not-allowed' : 'bg-sky-600 hover:bg-sky-700'
                }`}
              >
                {loading ? (
                  <span>Synthesizing Authoritative Guidance...</span>
                ) : (
                  <>
                    <Send className="w-3.5 h-3.5" />
                    <span>Retrieve & Synthesize</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Right Column: Grounded Response View & Citation Cards */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-6 lg:col-span-2 space-y-6">
            {ragResult ? (
              <>
                {/* Result Status Banner */}
                <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                  <div className="flex items-center space-x-2">
                    <span className={`px-2.5 py-0.5 rounded text-[11px] font-semibold border ${
                      ragResult.answer_type === 'GROUNDED_GUIDANCE'
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-amber-50 text-amber-700 border-amber-200'
                    }`}>
                      {ragResult.answer_type === 'GROUNDED_GUIDANCE' ? 'Authoritative Grounded Guidance' : 'System Abstention Notice'}
                    </span>
                    {ragResult.top_score && (
                      <span className="text-xs text-slate-400">
                        Hybrid Match Score: {(ragResult.top_score * 100).toFixed(1)}%
                      </span>
                    )}
                  </div>
                </div>

                {/* Synthesized Response */}
                <div className="bg-slate-50/70 p-4 rounded-xl border border-slate-200/80 text-xs text-slate-800 leading-relaxed whitespace-pre-line font-sans">
                  {ragResult.answer}
                </div>

                {/* Authoritative Citations & Source Excerpts */}
                {ragResult.evidence_excerpts && ragResult.evidence_excerpts.length > 0 && (
                  <div className="space-y-3">
                    <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                      <Bookmark className="w-4 h-4 text-sky-600" />
                      <span>Authoritative Document Citations & Page References</span>
                    </h4>

                    <div className="space-y-3">
                      {ragResult.evidence_excerpts.map((cit, idx) => (
                        <div key={idx} className="p-3.5 rounded-lg border border-slate-200 bg-white shadow-xs space-y-2">
                          <div className="flex items-start justify-between">
                            <div>
                              <span className="text-[10px] font-bold text-sky-700 uppercase tracking-wide">
                                {cit.authority}
                              </span>
                              <h5 className="font-semibold text-slate-900 text-xs mt-0.5">
                                {cit.document_title}
                              </h5>
                              <p className="text-[11px] text-slate-500">
                                Section: <span className="font-medium text-slate-700">{cit.section_name}</span> (Page {cit.page_number})
                              </p>
                            </div>
                            <span className="text-[10px] font-mono bg-slate-100 text-slate-600 px-2 py-0.5 rounded">
                              Page {cit.page_number}
                            </span>
                          </div>

                          <div className="p-2.5 bg-slate-50 rounded border-l-2 border-sky-500 text-[11px] text-slate-700 italic">
                            "{cit.excerpt}"
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Safety Boundary Disclaimer */}
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg text-[11px] text-slate-500">
                  <span className="font-semibold text-slate-700">Notice: </span>
                  {ragResult.disclaimer}
                </div>
              </>
            ) : (
              <div className="py-24 text-center text-slate-400 space-y-2">
                <BookOpen className="w-12 h-12 mx-auto text-slate-300" />
                <p className="text-sm font-semibold text-slate-600">No Query Executed</p>
                <p className="text-xs text-slate-400 max-w-sm mx-auto">
                  Select one of the curated dam inspection inquiries on the left or type your own question to retrieve citations from official CWC/DRIP guidelines.
                </p>
              </div>
            )}
          </div>
        </div>
      ) : (
        /* Statutory Guidelines Library Browser */
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-6 space-y-6">
          <div className="border-b border-slate-100 pb-3">
            <h3 className="text-sm font-bold text-slate-900">Ingested Dam Safety Regulatory Manuals</h3>
            <p className="text-xs text-slate-500">
              Preserved with hierarchical chapter, section, and page metadata for verifiable citations.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {guidelinesList.map((doc) => (
              <div key={doc.id} className="border border-slate-200 rounded-xl p-4 space-y-3 bg-slate-50/40">
                <div className="flex items-start justify-between">
                  <div>
                    <span className="text-[10px] font-bold text-sky-700 uppercase tracking-wide">
                      {doc.authority}
                    </span>
                    <h4 className="text-sm font-bold text-slate-900 mt-0.5">{doc.title}</h4>
                    <span className="text-[11px] text-slate-500 block">Published: {doc.publication_date}</span>
                  </div>
                  <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-sky-50 text-sky-700 border border-sky-100">
                    {doc.total_sections} Sections Ingested
                  </span>
                </div>

                <div className="space-y-1.5 pt-2 border-t border-slate-200/60">
                  {doc.sections?.map((sec: any, sIdx: number) => (
                    <div key={sIdx} className="p-2 rounded bg-white border border-slate-100 text-xs flex items-center justify-between">
                      <div>
                        <span className="font-semibold text-slate-800">{sec.section_name}</span>
                        <span className="text-[10px] text-slate-400 block font-mono">{sec.section_id}</span>
                      </div>
                      <span className="text-[10px] font-mono text-slate-500 bg-slate-50 px-2 py-0.5 rounded border border-slate-100">
                        Page {sec.page_number}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
