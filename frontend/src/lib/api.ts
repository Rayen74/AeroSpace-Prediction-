import type { EngineDetailResponse, FleetResponse } from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export async function fetchFleet(criticalThreshold: number): Promise<FleetResponse> {
  const res = await fetch(
    `${API_BASE}/api/fleet?critical_threshold=${criticalThreshold}`,
    { cache: "no-store" }
  );
  if (!res.ok) {
    throw new Error(`Failed to fetch fleet data (${res.status})`);
  }
  return res.json();
}

export async function fetchEngineDetail(
  unitId: number,
  criticalThreshold: number
): Promise<EngineDetailResponse> {
  const res = await fetch(
    `${API_BASE}/api/engines/${unitId}?critical_threshold=${criticalThreshold}`,
    { cache: "no-store" }
  );
  if (!res.ok) {
    throw new Error(`Failed to fetch engine #${unitId} (${res.status})`);
  }
  return res.json();
}
