import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import (
    ALL_COLS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODELS_DIR,
    RUL_CAP,
    USEFUL_SENSORS,
)
from src.metrics import compute_nasa_score, compute_rmse
from src.transformer import TimeSeriesTransformer

app = FastAPI(
    title="Aerospace Predictive Maintenance API",
    description="Lightweight inference API for the Custom Time-Series Transformer (NASA CMAPSS FD001).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class InferenceState:
    def __init__(self) -> None:
        with open(MODELS_DIR / "best_transformer_config.json", "r") as f:
            self.cfg: dict[str, Any] = json.load(f)

        with open(DATA_PROCESSED_DIR / "scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TimeSeriesTransformer(
            input_dim=len(USEFUL_SENSORS),
            d_model=self.cfg["d_model"],
            n_heads=4,
            d_ff=self.cfg["d_model"] * 4,
            num_layers=self.cfg["num_layers"],
            dropout=0.1,
            pooling="mean",
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(MODELS_DIR / "best_transformer.pth", map_location=self.device)
        )
        self.model.eval()

        self.df_test = pd.read_csv(
            DATA_RAW_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=ALL_COLS
        )
        self.df_rul = pd.read_csv(
            DATA_RAW_DIR / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"]
        )
        self.window_size: int = int(self.cfg["window_size"])
        self._fleet_cache: list[dict[str, Any]] | None = None

    def _build_window(self, df_unit: pd.DataFrame) -> np.ndarray:
        scaled_sensors = self.scaler.transform(df_unit[USEFUL_SENSORS])
        if len(scaled_sensors) < self.window_size:
            pad_len = self.window_size - len(scaled_sensors)
            pad = np.repeat(scaled_sensors[0:1], pad_len, axis=0)
            return np.vstack([pad, scaled_sensors])
        return scaled_sensors[-self.window_size :]

    def get_fleet_predictions(self) -> list[dict[str, Any]]:
        if self._fleet_cache is not None:
            return self._fleet_cache

        results: list[dict[str, Any]] = []
        windows = []
        unit_ids = list(range(1, 101))
        cycles_list = []

        for uid in unit_ids:
            df_unit = self.df_test[self.df_test["unit_id"] == uid]
            cycles_list.append(int(len(df_unit)))
            windows.append(self._build_window(df_unit))

        batch_tensor = torch.tensor(
            np.array(windows, dtype=np.float32), dtype=torch.float32
        ).to(self.device)
        with torch.no_grad():
            preds = self.model(batch_tensor).cpu().numpy()

        for idx, uid in enumerate(unit_ids):
            pred_rul = float(preds[idx])
            true_rul = float(min(self.df_rul.iloc[uid - 1]["RUL"], RUL_CAP))
            results.append(
                {
                    "unit_id": uid,
                    "cycles": cycles_list[idx],
                    "predicted_rul": round(pred_rul, 2),
                    "true_rul": round(true_rul, 2),
                    "error": round(pred_rul - true_rul, 2),
                }
            )

        self._fleet_cache = results
        return results


state = InferenceState()


def classify_health(predicted_rul: float, critical_threshold: int) -> str:
    warning_threshold = critical_threshold + 25
    if predicted_rul <= critical_threshold:
        return "Critical"
    if predicted_rul <= warning_threshold:
        return "Warning"
    return "Nominal"


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "device": str(state.device),
        "model_config": {
            "window_size": state.window_size,
            "d_model": state.cfg["d_model"],
            "num_layers": state.cfg["num_layers"],
            "n_heads": 4,
            "input_dim": len(USEFUL_SENSORS),
        },
    }


@app.get("/api/fleet")
def get_fleet(critical_threshold: int = Query(30, ge=5, le=80)):
    base_fleet = state.get_fleet_predictions()
    engines = []
    nominal_count = 0
    warning_count = 0
    critical_count = 0

    for item in base_fleet:
        status = classify_health(item["predicted_rul"], critical_threshold)
        if status == "Nominal":
            nominal_count += 1
        elif status == "Warning":
            warning_count += 1
        else:
            critical_count += 1
        engines.append({**item, "status": status})

    y_true = np.array([e["true_rul"] for e in engines], dtype=np.float32)
    y_pred = np.array([e["predicted_rul"] for e in engines], dtype=np.float32)

    return {
        "summary": {
            "total_engines": len(engines),
            "nominal_count": nominal_count,
            "warning_count": warning_count,
            "critical_count": critical_count,
            "avg_predicted_rul": round(float(np.mean(y_pred)), 2),
            "rmse": round(compute_rmse(y_true, y_pred), 4),
            "nasa_score": round(compute_nasa_score(y_true, y_pred), 2),
            "critical_threshold": critical_threshold,
            "warning_threshold": critical_threshold + 25,
        },
        "model_config": {
            "window_size": state.window_size,
            "d_model": state.cfg["d_model"],
            "num_layers": state.cfg["num_layers"],
            "n_heads": 4,
            "input_dim": len(USEFUL_SENSORS),
        },
        "engines": engines,
    }


@app.get("/api/engines/{unit_id}")
def get_engine_detail(unit_id: int, critical_threshold: int = Query(30, ge=5, le=80)):
    if unit_id < 1 or unit_id > 100:
        raise HTTPException(status_code=404, detail="Engine unit_id must be between 1 and 100.")

    df_unit = state.df_test[state.df_test["unit_id"] == unit_id].copy()
    if df_unit.empty:
        raise HTTPException(status_code=404, detail=f"No telemetry found for engine {unit_id}.")

    window = state._build_window(df_unit)
    input_tensor = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(state.device)

    with torch.no_grad():
        pred_rul, attn_maps = state.model(input_tensor, return_attention=True)
        pred_rul_val = float(pred_rul.item())

    final_attn = attn_maps[-1][0].mean(dim=0).cpu().numpy()
    true_rul = float(min(state.df_rul.iloc[unit_id - 1]["RUL"], RUL_CAP))
    status = classify_health(pred_rul_val, critical_threshold)

    total_cycles = len(df_unit)
    window_start_cycle = max(1, total_cycles - state.window_size + 1)

    telemetry = []
    for _, row in df_unit.iterrows():
        cycle = int(row["time_cycles"])
        entry: dict[str, Any] = {
            "cycle": cycle,
            "in_window": cycle >= window_start_cycle,
        }
        for s in USEFUL_SENSORS:
            entry[s] = round(float(row[s]), 4)
        telemetry.append(entry)

    return {
        "unit_id": unit_id,
        "cycles": total_cycles,
        "window_size": state.window_size,
        "window_start_cycle": window_start_cycle,
        "predicted_rul": round(pred_rul_val, 2),
        "true_rul": round(true_rul, 2),
        "error": round(pred_rul_val - true_rul, 2),
        "status": status,
        "useful_sensors": USEFUL_SENSORS,
        "telemetry": telemetry,
        "attention_matrix": np.round(final_attn, 5).tolist(),
    }
