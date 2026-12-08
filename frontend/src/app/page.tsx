"use client";

import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, RefreshCw } from "lucide-react";
import { AttentionHeatmap } from "@/components/AttentionHeatmap";
import { FleetOverview } from "@/components/FleetOverview";
import { Sidebar, type NavTab } from "@/components/Sidebar";
import { TelemetryChart } from "@/components/TelemetryChart";
import { TurbofanVisual } from "@/components/TurbofanVisual";
import { fetchEngineDetail, fetchFleet } from "@/lib/api";
import type { EngineDetailResponse, FleetResponse } from "@/lib/types";

export default function DashboardPage() {
  const [activeTab, setActiveTab] = useState<NavTab>("fleet");
  const [selectedUnit, setSelectedUnit] = useState<number>(34);
  const [criticalThreshold, setCriticalThreshold] = useState<number>(30);

  const [fleet, setFleet] = useState<FleetResponse | null>(null);
  const [engineDetail, setEngineDetail] = useState<EngineDetailResponse | null>(null);
  const [loadingFleet, setLoadingFleet] = useState<boolean>(true);
  const [loadingEngine, setLoadingEngine] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadFleet = useCallback(async () => {
    setLoadingFleet(true);
    setError(null);
    try {
      const data = await fetchFleet(criticalThreshold);
      setFleet(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to reach ML backend API.");
    } finally {
      setLoadingFleet(false);
    }
  }, [criticalThreshold]);

  const loadEngine = useCallback(async () => {
    setLoadingEngine(true);
    setError(null);
    try {
      const data = await fetchEngineDetail(selectedUnit, criticalThreshold);
      setEngineDetail(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load engine telemetry.");
    } finally {
      setLoadingEngine(false);
    }
  }, [selectedUnit, criticalThreshold]);

  useEffect(() => {
    loadFleet();
  }, [loadFleet]);

  useEffect(() => {
    loadEngine();
  }, [loadEngine]);

  const handleSelectUnitFromFleet = (unitId: number) => {
    setSelectedUnit(unitId);
    setActiveTab("diagnostics");
  };

  const statusBadge =
    engineDetail?.status === "Critical"
      ? "border-red-200 bg-red-50 text-red-700"
      : engineDetail?.status === "Warning"
      ? "border-amber-200 bg-amber-50 text-amber-700"
      : "border-teal-200 bg-teal-50 text-teal-700";

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 lg:flex-row">
      <Sidebar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        selectedUnit={selectedUnit}
        onUnitChange={setSelectedUnit}
        criticalThreshold={criticalThreshold}
        onThresholdChange={setCriticalThreshold}
        modelConfig={fleet?.model_config}
      />

      <main className="flex-1 p-5 lg:p-8">
        <header className="mb-6 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold tracking-tight text-slate-900">
              Aerospace Predictive Maintenance
            </h2>
            <p className="text-sm text-slate-500">
              Real-time RUL estimation powered by the trained Custom Time-Series Transformer.
            </p>
          </div>

          {engineDetail && (
            <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-2.5 shadow-sm">
              <TurbofanVisual
                status={engineDetail.status}
                predictedRul={engineDetail.predicted_rul}
                size={52}
              />
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-sm font-bold text-slate-900">
                    Engine #{engineDetail.unit_id}
                  </span>
                  <span
                    className={`rounded-full border px-2 py-0.5 text-xs font-semibold ${statusBadge}`}
                  >
                    {engineDetail.status}
                  </span>
                </div>
                <p className="text-xs text-slate-500">
                  Predicted:{" "}
                  <span className="font-mono font-semibold text-slate-800">
                    {engineDetail.predicted_rul.toFixed(1)}
                  </span>{" "}
                  cycles | Actual:{" "}
                  <span className="font-mono font-semibold text-slate-800">
                    {engineDetail.true_rul.toFixed(1)}
                  </span>
                </p>
              </div>
            </div>
          )}
        </header>

        {error && (
          <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
            <div className="flex items-center gap-2.5">
              <AlertCircle className="h-5 w-5 text-red-600" />
              <span>
                {error} — Ensure the FastAPI backend is running on{" "}
                <code className="rounded bg-red-100 px-1.5 py-0.5 font-mono text-xs">
                  http://127.0.0.1:8000
                </code>
                .
              </span>
            </div>
            <button
              type="button"
              onClick={() => {
                loadFleet();
                loadEngine();
              }}
              className="inline-flex items-center gap-1.5 rounded-lg bg-red-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-700"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          </div>
        )}

        <AnimatePresence mode="wait">
          {activeTab === "fleet" && (
            <motion.section
              key="fleet"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.2 }}
            >
              {loadingFleet && !fleet ? (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                  {Array.from({ length: 4 }).map((_, i) => (
                    <div
                      key={i}
                      className="h-28 animate-pulse rounded-xl border border-slate-200 bg-white"
                    />
                  ))}
                </div>
              ) : fleet ? (
                <FleetOverview
                  fleet={fleet}
                  selectedUnit={selectedUnit}
                  onSelectUnit={handleSelectUnitFromFleet}
                />
              ) : null}
            </motion.section>
          )}

          {activeTab === "diagnostics" && (
            <motion.section
              key="diagnostics"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.2 }}
              className="space-y-6"
            >
              {loadingEngine && !engineDetail ? (
                <div className="h-80 animate-pulse rounded-xl border border-slate-200 bg-white" />
              ) : engineDetail ? (
                <>
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                    <div className="flex items-center gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                      <TurbofanVisual
                        status={engineDetail.status}
                        predictedRul={engineDetail.predicted_rul}
                        size={88}
                      />
                      <div>
                        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                          Health Status
                        </p>
                        <p className="mt-1 text-xl font-bold text-slate-900">
                          {engineDetail.status}
                        </p>
                        <p className="text-xs text-slate-500">
                          {engineDetail.cycles} logged cycles
                        </p>
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Predicted RUL
                      </p>
                      <p className="mt-2 text-3xl font-bold text-sky-700">
                        {engineDetail.predicted_rul.toFixed(1)}{" "}
                        <span className="text-sm font-normal text-slate-500">cycles</span>
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        Alert threshold: ≤ {criticalThreshold} cycles
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Actual vs. Predicted Error
                      </p>
                      <p className="mt-2 text-3xl font-bold text-slate-900">
                        {engineDetail.error >= 0
                          ? `+${engineDetail.error.toFixed(1)}`
                          : engineDetail.error.toFixed(1)}{" "}
                        <span className="text-sm font-normal text-slate-500">cycles</span>
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        Ground-truth RUL: {engineDetail.true_rul.toFixed(1)} cycles
                      </p>
                    </div>
                  </div>

                  <TelemetryChart engine={engineDetail} />
                </>
              ) : null}
            </motion.section>
          )}

          {activeTab === "attention" && (
            <motion.section
              key="attention"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.2 }}
            >
              {loadingEngine && !engineDetail ? (
                <div className="h-96 animate-pulse rounded-xl border border-slate-200 bg-white" />
              ) : engineDetail ? (
                <AttentionHeatmap engine={engineDetail} />
              ) : null}
            </motion.section>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}
