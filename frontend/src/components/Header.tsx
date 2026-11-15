import React from 'react';
import { NavTab } from './Navigation';
import { ShieldCheck, Plus, Bell, User, LogOut } from 'lucide-react';
import { useAuth, getDisplayName } from './AuthGate';

const getInitials = (name: string) => {
  const userNumber = name.match(/^User(\d+)$/);
  if (userNumber) return `U${userNumber[1]}`;
  return name
    .split(/\s+/)
    .filter((part) => part && !part.endsWith('.')) // skip titles like "Er." / "Dr."
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join('');
};

interface HeaderProps {
  currentTab: NavTab;
  onNewInspection: () => void;
}

export const Header: React.FC<HeaderProps> = ({ currentTab, onNewInspection }) => {
  const { user, logout } = useAuth();
  const displayName = getDisplayName(user);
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
            {getInitials(displayName)}
          </div>
          <span className="hidden md:inline">{displayName}</span>
        </div>

        <button
          onClick={logout}
          title="Sign out"
          className="px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-100 rounded-lg transition flex items-center space-x-1.5"
        >
          <LogOut className="w-4 h-4" />
          <span className="hidden sm:inline">Sign out</span>
        </button>
      </div>
    </header>
  );
};
