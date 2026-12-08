"use client";

import { useState } from "react";
import type { EngineDetailResponse } from "@/lib/types";

interface AttentionHeatmapProps {
  engine: EngineDetailResponse;
}

export function AttentionHeatmap({ engine }: AttentionHeatmapProps) {
  const matrix = engine.attention_matrix;
  const size = matrix.length;
  const [hovered, setHovered] = useState<{ q: number; k: number; val: number } | null>(null);

  if (!size) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
        No attention weights available for this engine.
      </div>
    );
  }

  let maxVal = 0;
  for (const row of matrix) {
    for (const v of row) {
      if (v > maxVal) maxVal = v;
    }
  }
  const safeMax = maxVal > 0 ? maxVal : 1;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Transformer Self-Attention Heatmap (Final Encoder Layer)
          </h2>
          <p className="text-xs text-slate-500">
            Averaged across all 4 attention heads over the {size}-cycle window (cycles{" "}
            {engine.window_start_cycle}–{engine.cycles}).
          </p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-mono text-slate-700">
          {hovered
            ? `Query t+${hovered.q} → Key t+${hovered.k} | Weight: ${hovered.val.toFixed(4)}`
            : "Hover any cell to inspect attention weight"}
        </div>
      </div>

      <div className="overflow-x-auto">
        <div
          className="grid gap-[1px] rounded-lg border border-slate-200 bg-slate-200 p-1"
          style={{
            gridTemplateColumns: `repeat(${size}, minmax(8px, 1fr))`,
            maxWidth: "620px",
          }}
        >
          {matrix.map((row, qIdx) =>
            row.map((val, kIdx) => {
              const intensity = Math.min(1, val / safeMax);
              return (
                <div
                  key={`${qIdx}-${kIdx}`}
                  onMouseEnter={() => setHovered({ q: qIdx, k: kIdx, val })}
                  className="aspect-square cursor-crosshair transition-transform hover:scale-125"
                  style={{
                    backgroundColor: `rgba(2, 132, 199, ${0.08 + intensity * 0.92})`,
                  }}
                  title={`Q:${qIdx} K:${kIdx} = ${val.toFixed(4)}`}
                />
              );
            })
          )}
        </div>
      </div>

      <div className="mt-3 flex items-center gap-2 text-xs text-slate-500">
        <span>Low attention</span>
        <div className="h-2.5 w-32 rounded-full bg-gradient-to-r from-sky-100 to-sky-600" />
        <span>High attention</span>
      </div>
    </div>
  );
}
