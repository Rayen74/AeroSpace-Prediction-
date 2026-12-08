"use client";

import { motion } from "framer-motion";
import type { HealthStatus } from "@/lib/types";

interface TurbofanVisualProps {
  status: HealthStatus;
  predictedRul: number;
  size?: number;
}

const STATUS_COLORS: Record<HealthStatus, { ring: string; blade: string; glow: string }> = {
  Nominal: { ring: "#0D9488", blade: "#0284C7", glow: "rgba(13, 148, 136, 0.15)" },
  Warning: { ring: "#D97706", blade: "#F59E0B", glow: "rgba(217, 119, 6, 0.18)" },
  Critical: { ring: "#DC2626", blade: "#EF4444", glow: "rgba(220, 38, 38, 0.22)" },
};

export function TurbofanVisual({ status, predictedRul, size = 112 }: TurbofanVisualProps) {
  const colors = STATUS_COLORS[status];
  const duration = status === "Critical" ? 1.8 : status === "Warning" ? 3.2 : 5.0;

  return (
    <div
      className="relative flex items-center justify-center rounded-full border border-slate-200 bg-white shadow-sm"
      style={{
        width: size,
        height: size,
        boxShadow: `0 0 24px ${colors.glow}`,
      }}
      aria-label={`Turbofan status ${status}, predicted RUL ${predictedRul} cycles`}
    >
      <svg viewBox="0 0 100 100" className="h-full w-full p-1.5">
        <circle
          cx="50"
          cy="50"
          r="44"
          fill="none"
          stroke="#E2E8F0"
          strokeWidth="3"
        />
        <circle
          cx="50"
          cy="50"
          r="44"
          fill="none"
          stroke={colors.ring}
          strokeWidth="3"
          strokeDasharray="276.46"
          strokeDashoffset={276.46 * (1 - Math.min(1, Math.max(0.05, predictedRul / 125)))}
          strokeLinecap="round"
          transform="rotate(-90 50 50)"
        />
      </svg>

      <motion.svg
        viewBox="0 0 100 100"
        className="absolute inset-0 h-full w-full p-4"
        animate={{ rotate: 360 }}
        transition={{ repeat: Infinity, duration, ease: "linear" }}
      >
        {Array.from({ length: 8 }).map((_, i) => (
          <path
            key={i}
            d="M50 50 L46 18 Q50 14 54 18 Z"
            fill={colors.blade}
            opacity={0.85}
            transform={`rotate(${i * 45} 50 50)`}
          />
        ))}
        <circle cx="50" cy="50" r="10" fill="#0F172A" />
        <circle cx="50" cy="50" r="4" fill="#F8FAFC" />
      </motion.svg>
    </div>
  );
}
