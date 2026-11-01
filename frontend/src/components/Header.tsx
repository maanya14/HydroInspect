import React from 'react';
import { NavTab } from './Navigation';
import { ShieldCheck, Plus, Bell, User } from 'lucide-react';

interface HeaderProps {
  currentTab: NavTab;
  onNewInspection: () => void;
}

export const Header: React.FC<HeaderProps> = ({ currentTab, onNewInspection }) => {
  const getTabTitle = (tab: NavTab) => {
    switch (tab) {
      case 'overview':
        return 'Executive Overview & Infrastructure Analytics';
      case 'assets':
        return 'Dam Assets & Component Inventory';
      case 'inspections':
        return 'Inspection Timeline & Records';
      case 'analysis':
        return 'AI Vision Defect Analysis Studio';
      case 'comparison':
        return 'Longitudinal Registration & Change Tracking';
      case 'assistant':
        return 'RAG Technical Assistant & Guidelines';
      case 'copilot':
        return 'Agentic Inspection Copilot';
      case 'reports':
        return 'Official PDF Inspection Reports';
      case 'evaluation':
        return 'Research Evaluation & Model Benchmarks';
      default:
        return 'HydroInspect Platform';
    }
  };

  return (
    <header className="h-16 bg-white border-b border-slate-200 px-6 flex items-center justify-between flex-shrink-0 z-10">
      <div className="flex items-center space-x-3">
        <h2 className="text-sm font-bold text-slate-800 tracking-tight">
          {getTabTitle(currentTab)}
        </h2>
        <span className="hidden sm:inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-emerald-50 text-emerald-700 border border-emerald-100">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 mr-1.5"></span>
          FastAPI & PyTorch Connected
        </span>
      </div>

      <div className="flex items-center space-x-3">
        <button
          onClick={onNewInspection}
          className="px-3.5 py-1.5 bg-sky-600 hover:bg-sky-700 text-white text-xs font-semibold rounded-lg shadow-sm transition flex items-center space-x-1.5"
        >
          <Plus className="w-4 h-4" />
          <span className="hidden sm:inline">New Inspection</span>
        </button>

        <div className="h-6 w-px bg-slate-200"></div>

        <div className="flex items-center space-x-2 text-xs text-slate-600 font-medium">
          <div className="w-7 h-7 rounded-full bg-slate-100 border border-slate-200 flex items-center justify-center text-slate-700 font-bold text-xs">
            RV
          </div>
          <span className="hidden md:inline">Er. Rajesh Verma (CWC)</span>
        </div>
      </div>
    </header>
  );
};
