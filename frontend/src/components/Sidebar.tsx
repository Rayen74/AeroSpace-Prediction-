"use client";

import { Activity, Cpu, LayoutDashboard, Plane, SlidersHorizontal } from "lucide-react";
import type { ModelConfig } from "@/lib/types";

export type NavTab = "fleet" | "diagnostics" | "attention";

interface SidebarProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  selectedUnit: number;
  onUnitChange: (unitId: number) => void;
  criticalThreshold: number;
  onThresholdChange: (val: number) => void;
  modelConfig?: ModelConfig;
}

const NAV_ITEMS: { id: NavTab; label: string; icon: typeof LayoutDashboard }[] = [
  { id: "fleet", label: "Fleet Overview", icon: LayoutDashboard },
  { id: "diagnostics", label: "Engine Diagnostics", icon: Activity },
  { id: "attention", label: "Attention & Explainability", icon: Cpu },
];

export function Sidebar({
  activeTab,
  onTabChange,
  selectedUnit,
  onUnitChange,
  criticalThreshold,
  onThresholdChange,
  modelConfig,
}: SidebarProps) {
  return (
    <aside className="flex w-full flex-col justify-between border-b border-slate-200 bg-white p-5 lg:min-h-screen lg:w-72 lg:border-b-0 lg:border-r">
      <div className="space-y-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-900 text-sky-400">
            <Plane className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-slate-900">
              AeroPHM Monitor
            </h1>
            <p className="text-xs text-slate-500">NASA CMAPSS FD001</p>
          </div>
        </div>

        <nav className="space-y-1" aria-label="Dashboard navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm font-medium transition-colors ${
                  active
                    ? "bg-sky-50 text-sky-700"
                    : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                }`}
              >
                <Icon className={`h-4 w-4 ${active ? "text-sky-600" : "text-slate-400"}`} />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="space-y-4 border-t border-slate-200 pt-5">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Monitoring Controls
          </div>

          <div>
            <label
              htmlFor="engine-selector"
              className="mb-1.5 block text-xs font-medium text-slate-700"
            >
              Turbofan Engine (Test ID 1–100)
            </label>
            <select
              id="engine-selector"
              value={selectedUnit}
              onChange={(e) => onUnitChange(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-900 shadow-sm focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
            >
              {Array.from({ length: 100 }, (_, i) => i + 1).map((id) => (
                <option key={id} value={id}>
                  Engine #{id}
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label
                htmlFor="threshold-slider"
                className="text-xs font-medium text-slate-700"
              >
                Critical Alert Threshold
              </label>
              <span className="rounded bg-amber-50 px-2 py-0.5 text-xs font-semibold text-amber-700">
                {criticalThreshold} cycles
              </span>
            </div>
            <input
              id="threshold-slider"
              type="range"
              min={10}
              max={60}
              step={5}
              value={criticalThreshold}
              onChange={(e) => onThresholdChange(Number(e.target.value))}
              className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-sky-600"
            />
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>10</span>
              <span>Warning: ≤ {criticalThreshold + 25}</span>
              <span>60</span>
            </div>
          </div>
        </div>
      </div>

      {modelConfig && (
        <div className="mt-6 rounded-xl border border-slate-200 bg-slate-50 p-3.5">
          <p className="text-xs font-semibold text-slate-800">
            Transformer Architecture
          </p>
          <dl className="mt-2 grid grid-cols-2 gap-y-1 text-xs">
            <dt className="text-slate-500">Window (L)</dt>
            <dd className="text-right font-mono font-medium text-slate-900">
              {modelConfig.window_size}
            </dd>
            <dt className="text-slate-500">Latent Dim</dt>
            <dd className="text-right font-mono font-medium text-slate-900">
              {modelConfig.d_model}
            </dd>
            <dt className="text-slate-500">Encoders</dt>
            <dd className="text-right font-mono font-medium text-slate-900">
              {modelConfig.num_layers} × {modelConfig.n_heads}h
            </dd>
          </dl>
        </div>
      )}
    </aside>
  );
}
