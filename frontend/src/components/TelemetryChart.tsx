"use client";

import { useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { EngineDetailResponse } from "@/lib/types";

interface TelemetryChartProps {
  engine: EngineDetailResponse;
}

const SENSOR_LABELS: Record<string, string> = {
  sensor_2: "LPC Outlet Temp (T24)",
  sensor_3: "HPC Outlet Temp (T30)",
  sensor_4: "LPT Outlet Temp (T50)",
  sensor_7: "HPC Outlet Pressure (P30)",
  sensor_8: "Physical Fan Speed (Nf)",
  sensor_9: "Physical Core Speed (Nc)",
  sensor_11: "HPC Static Pressure (Ps30)",
  sensor_12: "Fuel Flow Ratio (phi)",
  sensor_13: "Corrected Fan Speed (NRf)",
  sensor_14: "Corrected Core Speed (NRc)",
  sensor_15: "Bypass Ratio (BPR)",
  sensor_17: "Bleed Enthalpy (htBleed)",
  sensor_20: "HPT Coolant Bleed (W31)",
  sensor_21: "LPT Coolant Bleed (W32)",
};

export function TelemetryChart({ engine }: TelemetryChartProps) {
  const [selectedSensor, setSelectedSensor] = useState<string>(
    engine.useful_sensors.includes("sensor_4") ? "sensor_4" : engine.useful_sensors[0]
  );

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Sensor Telemetry — Engine #{engine.unit_id}
          </h2>
          <p className="text-xs text-slate-500">
            Shaded region marks the active {engine.window_size}-cycle Transformer window (cycles{" "}
            {engine.window_start_cycle}–{engine.cycles}).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="sensor-select" className="text-xs font-medium text-slate-600">
            Sensor:
          </label>
          <select
            id="sensor-select"
            value={selectedSensor}
            onChange={(e) => setSelectedSensor(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900 focus:border-sky-500 focus:outline-none"
          >
            {engine.useful_sensors.map((s) => (
              <option key={s} value={s}>
                {s} — {SENSOR_LABELS[s] || "Sensor"}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={engine.telemetry}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis
              dataKey="cycle"
              tick={{ fontSize: 11, fill: "#475569" }}
              label={{ value: "Flight Cycle", position: "insideBottom", offset: -2, fontSize: 11 }}
            />
            <YAxis
              domain={["auto", "auto"]}
              tick={{ fontSize: 11, fill: "#475569" }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#FFFFFF",
                borderColor: "#E2E8F0",
                borderRadius: "8px",
                fontSize: "12px",
              }}
            />
            <ReferenceArea
              x1={engine.window_start_cycle}
              x2={engine.cycles}
              fill="#0284C7"
              fillOpacity={0.1}
            />
            <Line
              type="monotone"
              dataKey={selectedSensor}
              stroke="#0284C7"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, fill: "#0D9488" }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
