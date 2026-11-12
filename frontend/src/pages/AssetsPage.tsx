import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import { Asset, Component } from '../types';
import { Landmark, Plus, ChevronRight, Layers, MapPin, Calendar, ArrowUpRight } from 'lucide-react';

interface AssetsPageProps {
  onSelectComponentForInspection: (assetId: number, compId: number) => void;
}

export const AssetsPage: React.FC<AssetsPageProps> = ({ onSelectComponentForInspection }) => {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [selectedAsset, setSelectedAsset] = useState<Asset | null>(null);
  const [loading, setLoading] = useState(true);
  const [assetsError, setAssetsError] = useState<string | null>(null);

  // New Asset Modal state
  const [showAddModal, setShowAddModal] = useState(false);
  const [showAddComponentModal, setShowAddComponentModal] = useState(false);
  const [savingComponent, setSavingComponent] = useState(false);
  const [componentError, setComponentError] = useState<string | null>(null);
  const [newComponent, setNewComponent] = useState({
    name: '',
    component_type: 'Spillway',
    identifier_code: '',
    material: 'Mass Concrete',
    elevation_level: '',
    description: '',
  });
  const [newAsset, setNewAsset] = useState({
    name: '',
    asset_type: 'Concrete Gravity Dam',
    location: '',
    river_basin: 'Ganga River Basin',
    height_meters: 150,
    crest_length_meters: 500,
    commissioning_year: 1980,
    description: '',
  });

  const loadAssets = () => {
    setLoading(true);
    setAssetsError(null);
    api.getAssets()
      .then((data) => {
        setAssets(data);
        if (data.length > 0 && !selectedAsset) {
          setSelectedAsset(data[0]);
        } else if (selectedAsset) {
          const updated = data.find((a) => a.id === selectedAsset.id);
          if (updated) setSelectedAsset(updated);
        }
      })
      .catch((err) => {
        console.error('Failed to load assets', err);
        setAssetsError(err instanceof Error ? err.message : 'Failed to load registered dams.');
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadAssets();
  }, []);

  const handleCreateAsset = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await api.createAsset(newAsset);
      setShowAddModal(false);
      loadAssets();
    } catch (err: any) {
      alert(`Error creating asset: ${err.message}`);
    }
  };

  const handleCreateComponent = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedAsset) return;

    setSavingComponent(true);
    setComponentError(null);
    try {
      await api.createComponent(selectedAsset.id, {
        ...newComponent,
        elevation_level: newComponent.elevation_level ? Number(newComponent.elevation_level) : undefined,
      });
      setShowAddComponentModal(false);
      setNewComponent({
        name: '',
        component_type: 'Spillway',
        identifier_code: '',
        material: 'Mass Concrete',
        elevation_level: '',
        description: '',
      });
      loadAssets();
    } catch (err) {
      setComponentError(err instanceof Error ? err.message : 'Failed to create component.');
    } finally {
      setSavingComponent(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900 tracking-tight">Hydropower Assets & Structural Components</h2>
          <p className="text-xs text-slate-500 mt-1">
            Registered concrete dams, spillways, drainage galleries, and monitoring locations across Indian river basins.
          </p>
        </div>
        <button
          onClick={() => setShowAddModal(true)}
          className="px-3.5 py-2 bg-sky-600 hover:bg-sky-700 text-white text-xs font-semibold rounded-lg shadow-sm transition flex items-center space-x-1.5 self-start"
        >
          <Plus className="w-4 h-4" />
          <span>Register New Dam</span>
        </button>
      </div>

      {/* Grid of Assets & Component Details */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left: Asset List */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 space-y-3 lg:col-span-1">
          <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wider px-1">Registered Hydropower Dams</h3>
          <div className="space-y-2">
            {loading ? (
              <div className="py-8 text-center text-slate-400 text-xs">Loading registered dams…</div>
            ) : assetsError ? (
              <div className="py-8 text-center text-rose-600 text-xs">{assetsError}</div>
            ) : assets.length === 0 ? (
              <div className="py-8 text-center text-slate-400 text-xs">
                No dams registered yet. Click &quot;Register New Dam&quot; above to add an authentic structure.
              </div>
            ) : (
              assets.map((asset) => {
                const isSelected = selectedAsset?.id === asset.id;
                return (
                  <div
                    key={asset.id}
                    onClick={() => setSelectedAsset(asset)}
                    className={`p-3.5 rounded-lg border cursor-pointer transition text-xs ${
                      isSelected
                        ? 'border-sky-500 bg-sky-50/50 shadow-sm'
                        : 'border-slate-200 hover:border-slate-300 hover:bg-slate-50/60'
                    }`}
                  >
                    <div className="flex items-start justify-between">
                      <div>
                        <h4 className="font-bold text-slate-900 text-sm">{asset.name}</h4>
                        <p className="text-[11px] text-slate-500 mt-0.5">{asset.asset_type}</p>
                      </div>
                      <span className="px-2 py-0.5 rounded text-[10px] font-medium bg-slate-100 text-slate-700">
                        {asset.components?.length || 0} Components
                      </span>
                    </div>
                    <div className="mt-2.5 pt-2 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-500">
                      <span className="flex items-center">
                        <MapPin className="w-3 h-3 mr-1 text-slate-400" />
                        {asset.location.split(',')[0]}
                      </span>
                      <span>H: {asset.height_meters}m</span>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Right: Selected Asset Components & Specification */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-6 lg:col-span-2 space-y-6">
          {selectedAsset ? (
            <>
              {/* Asset Header Info */}
              <div className="border-b border-slate-100 pb-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center space-x-2">
                    <div className="w-9 h-9 rounded-lg bg-sky-100 text-sky-700 flex items-center justify-center font-bold">
                      <Landmark className="w-5 h-5" />
                    </div>
                    <div>
                      <h3 className="text-lg font-bold text-slate-900">{selectedAsset.name}</h3>
                      <p className="text-xs text-slate-500">{selectedAsset.asset_type} • {selectedAsset.location}</p>
                    </div>
                  </div>
                  <span className="text-xs font-mono bg-slate-100 text-slate-700 px-2.5 py-1 rounded">
                    Est. {selectedAsset.commissioning_year}
                  </span>
                </div>

                <p className="text-xs text-slate-600 mt-3 leading-relaxed">
                  {selectedAsset.description || 'Major hydropower and flood retention facility subject to statutory Central Water Commission guidelines.'}
                </p>

                {/* Key Spec Badges */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-4">
                  <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-100 text-center">
                    <p className="text-[10px] text-slate-500 font-medium">Crest Height</p>
                    <p className="text-xs font-bold text-slate-900 mt-0.5">{selectedAsset.height_meters} meters</p>
                  </div>
                  <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-100 text-center">
                    <p className="text-[10px] text-slate-500 font-medium">Crest Length</p>
                    <p className="text-xs font-bold text-slate-900 mt-0.5">{selectedAsset.crest_length_meters} meters</p>
                  </div>
                  <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-100 text-center">
                    <p className="text-[10px] text-slate-500 font-medium">River Basin</p>
                    <p className="text-xs font-bold text-slate-900 mt-0.5 truncate">{selectedAsset.river_basin}</p>
                  </div>
                  <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-100 text-center">
                    <p className="text-[10px] text-slate-500 font-medium">Monitored Sections</p>
                    <p className="text-xs font-bold text-slate-900 mt-0.5">{selectedAsset.components?.length || 0}</p>
                  </div>
                </div>
              </div>

              {/* Components Table */}
              <div>
                <div className="flex items-center justify-between mb-3">
                  <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center space-x-1.5">
                    <Layers className="w-4 h-4 text-sky-600" />
                    <span>Inspection Components & Monolith Blocks</span>
                  </h4>
                  <span className="text-[11px] text-slate-400">Click component to inspect</span>
                  <button
                    type="button"
                    onClick={() => {
                      setComponentError(null);
                      setShowAddComponentModal(true);
                    }}
                    className="px-2.5 py-1 text-[11px] font-semibold bg-sky-50 text-sky-700 hover:bg-sky-100 rounded border border-sky-200 transition inline-flex items-center space-x-1"
                  >
                    <Plus className="w-3 h-3" />
                    <span>Add Component</span>
                  </button>
                </div>

                <div className="overflow-hidden border border-slate-200 rounded-lg">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
                      <tr>
                        <th className="py-2.5 px-3">Identifier Code</th>
                        <th className="py-2.5 px-3">Component Name</th>
                        <th className="py-2.5 px-3">Type</th>
                        <th className="py-2.5 px-3">Elevation</th>
                        <th className="py-2.5 px-3 text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {selectedAsset.components?.length ? selectedAsset.components.map((comp) => (
                        <tr key={comp.id} className="hover:bg-slate-50/70 transition">
                          <td className="py-2.5 px-3 font-mono font-semibold text-sky-700">{comp.identifier_code}</td>
                          <td className="py-2.5 px-3 font-medium text-slate-900">{comp.name}</td>
                          <td className="py-2.5 px-3">
                            <span className="px-2 py-0.5 rounded text-[10px] font-medium bg-slate-100 text-slate-700">
                              {comp.component_type}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 text-slate-600">{comp.elevation_level ? `${comp.elevation_level}m` : 'Base Level'}</td>
                          <td className="py-2.5 px-3 text-right">
                            <button
                              onClick={() => onSelectComponentForInspection(selectedAsset.id, comp.id)}
                              className="px-2.5 py-1 text-[11px] font-semibold bg-sky-50 text-sky-700 hover:bg-sky-100 rounded border border-sky-200 transition inline-flex items-center space-x-1"
                            >
                              <span>Inspect</span>
                              <ArrowUpRight className="w-3 h-3" />
                            </button>
                          </td>
                        </tr>
                      )) : (
                        <tr>
                          <td colSpan={5} className="py-6 px-3 text-center text-slate-500">
                            No components registered for this dam yet. Add a component to enable inspections.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          ) : (
            <div className="py-16 text-center text-slate-400 text-xs">
              {assets.length === 0
                ? "No dam assets registered yet. Click 'Register New Dam' above to add an authentic structure."
                : "Select a dam asset to inspect structural components."}
            </div>
          )}
        </div>
      </div>

      {/* Register Modal */}
      {showAddModal && (
        <div className="fixed inset-0 bg-slate-900/50 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-xl shadow-xl max-w-lg w-full p-6 border border-slate-200">
            <h3 className="text-base font-bold text-slate-900 mb-1">Register New Hydropower Dam Asset</h3>
            <p className="text-xs text-slate-500 mb-4">Add a new dam structure into the HydroInspect inspection registry.</p>

            <form onSubmit={handleCreateAsset} className="space-y-3 text-xs">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Dam Name</label>
                <input
                  type="text"
                  required
                  placeholder="e.g. Sardar Sarovar Dam"
                  value={newAsset.name}
                  onChange={(e) => setNewAsset({ ...newAsset, name: e.target.value })}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Asset Type</label>
                  <select
                    value={newAsset.asset_type}
                    onChange={(e) => setNewAsset({ ...newAsset, asset_type: e.target.value })}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  >
                    <option>Concrete Gravity Dam</option>
                    <option>Concrete Arch Dam</option>
                    <option>Buttress Dam</option>
                    <option>Concrete Spillway</option>
                  </select>
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">River Basin</label>
                  <input
                    type="text"
                    required
                    value={newAsset.river_basin}
                    onChange={(e) => setNewAsset({ ...newAsset, river_basin: e.target.value })}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  />
                </div>
              </div>

              <div>
                <label className="block font-medium text-slate-700 mb-1">Geographic Location</label>
                <input
                  type="text"
                  required
                  placeholder="e.g. Gujarat / Madhya Pradesh, India"
                  value={newAsset.location}
                  onChange={(e) => setNewAsset({ ...newAsset, location: e.target.value })}
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                />
              </div>

              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Height (m)</label>
                  <input
                    type="number"
                    step="0.1"
                    required
                    value={newAsset.height_meters}
                    onChange={(e) => setNewAsset({ ...newAsset, height_meters: parseFloat(e.target.value) })}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Crest (m)</label>
                  <input
                    type="number"
                    step="0.1"
                    required
                    value={newAsset.crest_length_meters}
                    onChange={(e) => setNewAsset({ ...newAsset, crest_length_meters: parseFloat(e.target.value) })}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Year Built</label>
                  <input
                    type="number"
                    required
                    value={newAsset.commissioning_year}
                    onChange={(e) => setNewAsset({ ...newAsset, commissioning_year: parseInt(e.target.value) })}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  />
                </div>
              </div>

              <div>
                <label className="block font-medium text-slate-700 mb-1">Operational Description</label>
                <textarea
                  rows={2}
                  value={newAsset.description}
                  onChange={(e) => setNewAsset({ ...newAsset, description: e.target.value })}
                  placeholder="Brief description of hydropower capacity, spillway gates, etc."
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                ></textarea>
              </div>

              <div className="flex justify-end space-x-2 pt-3 border-t border-slate-100">
                <button
                  type="button"
                  onClick={() => setShowAddModal(false)}
                  className="px-3.5 py-2 border border-slate-300 text-slate-700 font-medium rounded-lg hover:bg-slate-50 transition"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-4 py-2 bg-sky-600 hover:bg-sky-700 text-white font-semibold rounded-lg shadow-sm transition"
                >
                  Save Asset
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {showAddComponentModal && selectedAsset && (
        <div className="fixed inset-0 bg-slate-900/50 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-xl shadow-xl max-w-lg w-full p-6 border border-slate-200">
            <h3 className="text-base font-bold text-slate-900 mb-1">Add Inspection Component</h3>
            <p className="text-xs text-slate-500 mb-4">Register a real component or monolith for {selectedAsset.name}.</p>

            <form onSubmit={handleCreateComponent} className="space-y-3 text-xs">
              <div>
                <label className="block font-medium text-slate-700 mb-1">Component Name</label>
                <input
                  type="text"
                  required
                  value={newComponent.name}
                  onChange={(e) => setNewComponent({ ...newComponent, name: e.target.value })}
                  placeholder="e.g. Spillway Monolith 1"
                  className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Component Type</label>
                  <select
                    value={newComponent.component_type}
                    onChange={(e) => setNewComponent({ ...newComponent, component_type: e.target.value })}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  >
                    <option>Spillway</option>
                    <option>Gallery</option>
                    <option>Crest</option>
                    <option>Downstream Face</option>
                    <option>Stilling Basin</option>
                    <option>Monolith</option>
                  </select>
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Identifier Code</label>
                  <input
                    type="text"
                    required
                    value={newComponent.identifier_code}
                    onChange={(e) => setNewComponent({ ...newComponent, identifier_code: e.target.value })}
                    placeholder="e.g. SP-M01"
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Material</label>
                  <input
                    type="text"
                    value={newComponent.material}
                    onChange={(e) => setNewComponent({ ...newComponent, material: e.target.value })}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  />
                </div>
                <div>
                  <label className="block font-medium text-slate-700 mb-1">Elevation (m, optional)</label>
                  <input
                    type="number"
                    step="0.1"
                    value={newComponent.elevation_level}
                    onChange={(e) => setNewComponent({ ...newComponent, elevation_level: e.target.value })}
                    className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-sky-500"
                  />
                </div>
              </div>

              {componentError && <p className="text-rose-600">{componentError}</p>}

              <div className="flex justify-end space-x-2 pt-3 border-t border-slate-100">
                <button
                  type="button"
                  onClick={() => setShowAddComponentModal(false)}
                  disabled={savingComponent}
                  className="px-3.5 py-2 border border-slate-300 text-slate-700 font-medium rounded-lg hover:bg-slate-50 transition disabled:opacity-50"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={savingComponent}
                  className="px-4 py-2 bg-sky-600 hover:bg-sky-700 text-white font-semibold rounded-lg shadow-sm transition disabled:opacity-50"
                >
                  {savingComponent ? 'Saving…' : 'Save Component'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};
