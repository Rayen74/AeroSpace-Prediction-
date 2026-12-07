import numpy as np
import pandas as pd
import torch

from src.baselines import LSTMBaseline
from src.config import INPUT_DIM, USEFUL_SENSORS
from src.dataset import add_rul_target, create_sliding_windows, create_test_windows
from src.metrics import compute_nasa_score, compute_rmse, evaluate_predictions
from src.transformer import TimeSeriesTransformer


def _make_synthetic_df(num_units: int = 2, cycles_per_unit: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for unit_id in range(1, num_units + 1):
        for cycle in range(1, cycles_per_unit + 1):
            row = {"unit_id": unit_id, "time_cycles": cycle}
            for s in USEFUL_SENSORS:
                row[s] = float(rng.normal())
            rows.append(row)
    return pd.DataFrame(rows)


def test_synthetic_dataset_windowing():
    df = add_rul_target(_make_synthetic_df(num_units=2, cycles_per_unit=40), rul_cap=125)
    assert "RUL" in df.columns
    assert df["RUL"].max() <= 125

    X, y = create_sliding_windows(df, USEFUL_SENSORS, window_size=30)
    assert X.shape == (2 * (40 - 30 + 1), 30, INPUT_DIM)
    assert y.shape == (len(X),)

    df_rul = pd.DataFrame({"RUL": [10, 20]})
    X_te, y_te = create_test_windows(df, df_rul, USEFUL_SENSORS, window_size=50, rul_cap=125)
    assert X_te.shape == (2, 50, INPUT_DIM)
    assert y_te.tolist() == [10.0, 20.0]


def test_model_initialization_and_forward():
    x = torch.randn(4, 30, INPUT_DIM)
    transformer = TimeSeriesTransformer(
        input_dim=INPUT_DIM, d_model=16, n_heads=2, d_ff=32, num_layers=1, dropout=0.1
    )
    out_t = transformer(x)
    assert out_t.shape == (4,)

    lstm = LSTMBaseline(input_dim=INPUT_DIM, hidden_dim=16, num_layers=1, dropout=0.0)
    out_l = lstm(x)
    assert out_l.shape == (4,)


def test_metrics_computation():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([10.0, 22.0, 27.0])
    rmse = compute_rmse(y_true, y_pred)
    score = compute_nasa_score(y_true, y_pred)
    summary = evaluate_predictions(y_true, y_pred, model_name="SyntheticCheck")

    assert rmse > 0.0
    assert score > 0.0
    assert summary["rmse"] == rmse
    assert summary["nasa_score"] == score


def test_deepchecks_import_compatibility():
    from deepchecks.tabular import Dataset

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "RUL": [10.0, 5.0, 0.0]})
    ds = Dataset(df, label="RUL", cat_features=[])
    assert ds.label_name == "RUL"
