"use client";

import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, Gauge, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FleetResponse } from "@/lib/types";

interface FleetOverviewProps {
  fleet: FleetResponse;
  selectedUnit: number;
  onSelectUnit: (unitId: number) => void;
}

export function FleetOverview({
  fleet,
  selectedUnit,
  onSelectUnit,
}: FleetOverviewProps) {
  const { summary, engines } = fleet;
  const chartData = engines.slice(0, 30);

  const kpis = [
    {
      label: "Nominal Engines",
      value: summary.nominal_count,
      sub: `> ${summary.warning_threshold} cycles`,
      icon: CheckCircle2,
      color: "text-teal-600",
      bg: "bg-teal-50",
    },
    {
      label: "Preventive Warning",
      value: summary.warning_count,
      sub: `≤ ${summary.warning_threshold} cycles`,
      icon: AlertTriangle,
      color: "text-amber-600",
      bg: "bg-amber-50",
    },
    {
      label: "Critical Alerts",
      value: summary.critical_count,
      sub: `≤ ${summary.critical_threshold} cycles`,
      icon: ShieldAlert,
      color: "text-red-600",
      bg: "bg-red-50",
    },
    {
      label: "Fleet Test RMSE",
      value: `${summary.rmse.toFixed(2)}`,
      sub: `NASA S-Score: ${summary.nasa_score.toFixed(1)}`,
      icon: Gauge,
      color: "text-sky-600",
      bg: "bg-sky-50",
    },
  ];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {kpis.map((kpi, idx) => {
          const Icon = kpi.icon;
          return (
            <motion.div
              key={kpi.label}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: idx * 0.05 }}
              className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition-shadow hover:shadow-md"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  {kpi.label}
                </span>
                <div className={`rounded-lg p-2 ${kpi.bg}`}>
                  <Icon className={`h-4 w-4 ${kpi.color}`} />
                </div>
              </div>
              <p className="mt-3 text-2xl font-bold text-slate-900">{kpi.value}</p>
              <p className="mt-1 text-xs text-slate-500">{kpi.sub}</p>
            </motion.div>
          );
        })}
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Predicted vs. Actual RUL (Engines #1–30)
            </h2>
            <p className="text-xs text-slate-500">
              Click any engine in the table below to inspect its telemetry and attention map.
            </p>
          </div>
          <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700">
            Fleet Avg Predicted RUL: {summary.avg_predicted_rul} cycles
          </span>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="unit_id" tick={{ fontSize: 11, fill: "#475569" }} />
              <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#FFFFFF",
                  borderColor: "#E2E8F0",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Bar dataKey="true_rul" name="Actual RUL" fill="#94A3B8" radius={[3, 3, 0, 0]} />
              <Bar dataKey="predicted_rul" name="Predicted RUL" fill="#0284C7" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-3 text-base font-semibold text-slate-900">
          Fleet Health Roster (100 Engines)
        </h2>
        <div className="max-h-72 overflow-y-auto rounded-lg border border-slate-200">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2.5 font-semibold">Engine</th>
                <th className="px-3 py-2.5 font-semibold">Cycles</th>
                <th className="px-3 py-2.5 font-semibold">Predicted RUL</th>
                <th className="px-3 py-2.5 font-semibold">Actual RUL</th>
                <th className="px-3 py-2.5 font-semibold">Error</th>
                <th className="px-3 py-2.5 font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {engines.map((eng) => {
                const isSelected = eng.unit_id === selectedUnit;
                const badgeClass =
                  eng.status === "Critical"
                    ? "bg-red-50 text-red-700"
                    : eng.status === "Warning"
                    ? "bg-amber-50 text-amber-700"
                    : "bg-teal-50 text-teal-700";
                return (
                  <tr
                    key={eng.unit_id}
                    onClick={() => onSelectUnit(eng.unit_id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? "bg-sky-50/80" : "hover:bg-slate-50"
                    }`}
                  >
                    <td className="px-3 py-2 font-semibold text-slate-900">
                      #{eng.unit_id}
                    </td>
                    <td className="px-3 py-2 text-slate-600">{eng.cycles}</td>
                    <td className="px-3 py-2 font-mono text-slate-900">
                      {eng.predicted_rul.toFixed(1)}
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-600">
                      {eng.true_rul.toFixed(1)}
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-600">
                      {eng.error >= 0 ? `+${eng.error.toFixed(1)}` : eng.error.toFixed(1)}
                    </td>
                    <td className="px-3 py-2">
                      <span className={`rounded-full px-2 py-0.5 font-medium ${badgeClass}`}>
                        {eng.status}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
