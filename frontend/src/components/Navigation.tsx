import React from 'react';
import {
  LayoutDashboard, ShieldAlert, History, GitCompare,
  BookOpen, Bot, FileText, Cpu, Landmark, CheckCircle2
} from 'lucide-react';

export type NavTab =
  | 'overview'
  | 'assets'
  | 'inspections'
  | 'analysis'
  | 'comparison'
  | 'assistant'
  | 'copilot'
  | 'reports'
  | 'evaluation';

interface NavigationProps {
  currentTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
}

export const Navigation: React.FC<NavigationProps> = ({ currentTab, onSelectTab }) => {
  const navItems = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'assets', label: 'Assets & Structures', icon: Landmark },
    { id: 'inspections', label: 'Inspections', icon: History },
    { id: 'analysis', label: 'AI Defect Analysis', icon: ShieldAlert },
    { id: 'comparison', label: 'Historical Comparison', icon: GitCompare },
    { id: 'assistant', label: 'Technical Assistant (RAG)', icon: BookOpen },
    { id: 'copilot', label: 'Agentic Copilot', icon: Bot },
    { id: 'reports', label: 'Inspection Reports', icon: FileText },
    { id: 'evaluation', label: 'Research & Model Benchmarks', icon: Cpu },
  ];

  return (
    <aside className="w-64 bg-slate-900 text-slate-300 flex flex-col flex-shrink-0 border-r border-slate-800">
      {/* Brand Header */}
      <div className="p-5 border-b border-slate-800 flex items-center space-x-3">
        <div className="w-9 h-9 rounded-lg bg-sky-500/20 border border-sky-400/40 flex items-center justify-center text-sky-400 font-bold text-lg">
          HI
        </div>
        <div>
          <h1 className="text-white font-bold tracking-tight text-base leading-tight">HydroInspect</h1>
          <p className="text-xs text-slate-400 font-medium">Hydropower Dam AI</p>
        </div>
      </div>

      {/* Safety Pill */}
      <div className="px-4 py-2 bg-slate-950/60 border-b border-slate-800/80">
        <div className="flex items-center space-x-2 text-[11px] text-amber-400/90 font-medium">
          <span className="w-2 h-2 rounded-full bg-amber-400 animate-pulse"></span>
          <span>Decision Support Mode</span>
        </div>
      </div>

      {/* Navigation Links */}
      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = currentTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onSelectTab(item.id as NavTab)}
              className={`w-full flex items-center space-x-3 px-3 py-2.5 rounded-lg text-xs font-medium transition-all ${
                isActive
                  ? 'bg-sky-500 text-white font-semibold shadow-sm shadow-sky-500/30'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70'
              }`}
            >
              <Icon className={`w-4 h-4 ${isActive ? 'text-white' : 'text-slate-400'}`} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* User / Inspector Profile Card */}
      <div className="p-4 border-t border-slate-800 bg-slate-950/40">
        <div className="flex items-center space-x-3">
          <div className="w-8 h-8 rounded-full bg-slate-800 border border-slate-700 flex items-center justify-center text-xs font-semibold text-slate-300">
            RV
          </div>
          <div className="overflow-hidden">
            <p className="text-xs font-medium text-white truncate">Er. Rajesh Verma</p>
            <p className="text-[11px] text-slate-400 truncate">Chief Dam Inspector</p>
          </div>
        </div>
        <div className="mt-3 pt-2 border-t border-slate-800/60 flex items-center justify-between text-[11px] text-slate-500">
          <span>Authority: CWC India</span>
          <span className="inline-flex items-center text-emerald-400 font-medium">
            <CheckCircle2 className="w-3 h-3 mr-1" /> Verified
          </span>
        </div>
      </div>
    </aside>
  );
};
