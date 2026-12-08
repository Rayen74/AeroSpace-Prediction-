export type HealthStatus = "Nominal" | "Warning" | "Critical";

export interface ModelConfig {
  window_size: number;
  d_model: number;
  num_layers: number;
  n_heads: number;
  input_dim: number;
}

export interface FleetEngine {
  unit_id: number;
  cycles: number;
  predicted_rul: number;
  true_rul: number;
  error: number;
  status: HealthStatus;
}

export interface FleetSummary {
  total_engines: number;
  nominal_count: number;
  warning_count: number;
  critical_count: number;
  avg_predicted_rul: number;
  rmse: number;
  nasa_score: number;
  critical_threshold: number;
  warning_threshold: number;
}

export interface FleetResponse {
  summary: FleetSummary;
  model_config: ModelConfig;
  engines: FleetEngine[];
}

export interface TelemetryPoint {
  cycle: number;
  in_window: boolean;
  [sensor: string]: number | boolean;
}

export interface EngineDetailResponse {
  unit_id: number;
  cycles: number;
  window_size: number;
  window_start_cycle: number;
  predicted_rul: number;
  true_rul: number;
  error: number;
  status: HealthStatus;
  useful_sensors: string[];
  telemetry: TelemetryPoint[];
  attention_matrix: number[][];
}
