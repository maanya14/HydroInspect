import React, { useState } from 'react';
import { Navigation, NavTab } from './components/Navigation';
import { Header } from './components/Header';
import { OverviewPage } from './pages/OverviewPage';
import { AssetsPage } from './pages/AssetsPage';
import { InspectionsPage } from './pages/InspectionsPage';
import { AIDefectAnalysisPage } from './pages/AIDefectAnalysisPage';
import { HistoricalComparisonPage } from './pages/HistoricalComparisonPage';
import { TechnicalAIAssistantPage } from './pages/TechnicalAIAssistantPage';
import { AgenticCopilotPage } from './pages/AgenticCopilotPage';
import { ReportsPage } from './pages/ReportsPage';
import { ResearchEvaluationPage } from './pages/ResearchEvaluationPage';

export const App: React.FC = () => {
  const [currentTab, setCurrentTab] = useState<NavTab>('overview');

  // Cross-page state transitions
  const [activeAssetId, setActiveAssetId] = useState<number | undefined>(undefined);
  const [activeComponentId, setActiveComponentId] = useState<number | undefined>(undefined);
  const [activeRefInspectionId, setActiveRefInspectionId] = useState<number | undefined>(undefined);
  const [activeReportInspectionId, setActiveReportInspectionId] = useState<number | undefined>(undefined);

  const handleSelectComponentForInspection = (assetId: number, compId: number) => {
    setActiveAssetId(assetId);
    setActiveComponentId(compId);
    setCurrentTab('analysis');
  };

  const handleSelectInspection = (id: number) => {
    setActiveReportInspectionId(id);
    setCurrentTab('analysis');
  };

  const handleCompareWith = (refId: number) => {
    setActiveRefInspectionId(refId);
    setCurrentTab('comparison');
  };

  const handleNavigateToReport = (inspectionId: number) => {
    setActiveReportInspectionId(inspectionId);
    setCurrentTab('reports');
  };

  const renderContent = () => {
    switch (currentTab) {
      case 'overview':
        return <OverviewPage onNavigate={setCurrentTab} />;
      case 'assets':
        return <AssetsPage onSelectComponentForInspection={handleSelectComponentForInspection} />;
      case 'inspections':
        return (
          <InspectionsPage
            onSelectInspection={handleSelectInspection}
            onCompareWith={handleCompareWith}
            onGenerateReport={handleNavigateToReport}
          />
        );
      case 'analysis':
        return (
          <AIDefectAnalysisPage
            initialAssetId={activeAssetId}
            initialComponentId={activeComponentId}
            onNavigateToReport={handleNavigateToReport}
            onNavigateToCopilot={(id) => {
              setActiveReportInspectionId(id);
              setCurrentTab('copilot');
            }}
            onNavigateToAssets={() => setCurrentTab('assets')}
          />
        );
      case 'comparison':
        return <HistoricalComparisonPage initialRefId={activeRefInspectionId} />;
      case 'assistant':
        return <TechnicalAIAssistantPage />;
      case 'copilot':
        return (
          <AgenticCopilotPage
            onNavigateToReport={handleNavigateToReport}
            onNavigateToAssets={() => setCurrentTab('assets')}
          />
        );
      case 'reports':
        return <ReportsPage initialInspectionId={activeReportInspectionId} />;
      case 'evaluation':
        return <ResearchEvaluationPage />;
      default:
        return <OverviewPage onNavigate={setCurrentTab} />;
    }
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-50">
      {/* Left Sidebar */}
      <Navigation currentTab={currentTab} onSelectTab={setCurrentTab} />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <Header currentTab={currentTab} onNewInspection={() => setCurrentTab('analysis')} />
        <main className="flex-1 overflow-y-auto p-6">
          <div className="max-w-7xl mx-auto">
            {renderContent()}
          </div>
        </main>
      </div>
    </div>
  );
};

export default App;
