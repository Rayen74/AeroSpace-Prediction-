import numpy as np
import pandas as pd
import pytest
import torch

from src.config import RUL_CAP, USEFUL_SENSORS, WINDOW_SIZE
from src.transformer import TimeSeriesTransformer
from src.validation import (
    EngineLeakageCheck,
    TemporalFeatureDistributionCheck,
    TemporalInvalidValuesCheck,
    TemporalMissingValuesCheck,
    TransformerDeepchecksWrapper,
    build_deepchecks_dataset,
    build_temporal_dataframe,
    create_windows_with_metadata,
    run_data_integrity_suite,
    run_model_evaluation_suite,
    run_train_val_suite,
)


def _make_synthetic_df(unit_ids, cycles_per_unit=40, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for uid in unit_ids:
        for t in range(1, cycles_per_unit + 1):
            row = {"unit_id": uid, "time_cycles": t}
            for s in USEFUL_SENSORS:
                row[s] = float(rng.uniform(-0.8, 0.8))
            row["RUL"] = float(min(cycles_per_unit - t, RUL_CAP))
            rows.append(row)
    return pd.DataFrame(rows)


def test_create_windows_with_metadata_preserves_shape_and_ids():
    df = _make_synthetic_df([1, 2], cycles_per_unit=35)
    X, y, units, cycles = create_windows_with_metadata(df, USEFUL_SENSORS, WINDOW_SIZE)
    assert X.shape == (12, WINDOW_SIZE, len(USEFUL_SENSORS))
    assert y.shape == (12,)
    assert set(units.tolist()) == {1, 2}
    assert cycles.min() == WINDOW_SIZE
    assert cycles.max() == 35


def test_build_temporal_dataframe_avoids_flattening():
    df = _make_synthetic_df([1, 2], cycles_per_unit=35)
    X, y, units, cycles = create_windows_with_metadata(df, USEFUL_SENSORS, WINDOW_SIZE)
    temp_df, feature_cols = build_temporal_dataframe(X, y, units, cycles, USEFUL_SENSORS)
    assert len(feature_cols) == len(USEFUL_SENSORS) * 4  # 56 summary features, not 420
    assert "unit_id" in temp_df.columns
    assert "window_end_cycle" in temp_df.columns
    assert "RUL" in temp_df.columns


def test_custom_missing_and_invalid_checks():
    df = _make_synthetic_df([1, 2], cycles_per_unit=35)
    X, y, units, cycles = create_windows_with_metadata(df, USEFUL_SENSORS, WINDOW_SIZE)

    clean_ds = build_deepchecks_dataset(X, y, units, cycles, USEFUL_SENSORS)
    res_missing = TemporalMissingValuesCheck().run(clean_ds)
    assert res_missing.value["total_missing"] == 0

    res_invalid = TemporalInvalidValuesCheck().run(clean_ds)
    assert res_invalid.value["total_invalid"] == 0

    # Inject NaN and Inf/invalid RUL
    X_bad = X.copy()
    X_bad[0, -1, 0] = np.nan
    X_bad[1, -1, 1] = np.inf
    y_bad = y.copy()
    y_bad[2] = -5.0

    bad_ds = build_deepchecks_dataset(X_bad, y_bad, units, cycles, USEFUL_SENSORS)
    res_missing_bad = TemporalMissingValuesCheck().run(bad_ds)
    assert res_missing_bad.value["total_missing"] > 0

    res_invalid_bad = TemporalInvalidValuesCheck().run(bad_ds)
    assert res_invalid_bad.value["inf_count"] > 0
    assert res_invalid_bad.value["invalid_rul"] > 0


def test_engine_leakage_and_distribution_checks():
    df_tr = _make_synthetic_df([1, 2, 3], cycles_per_unit=35, seed=1)
    df_va = _make_synthetic_df([4, 5], cycles_per_unit=35, seed=2)
    X_tr, y_tr, u_tr, c_tr = create_windows_with_metadata(df_tr, USEFUL_SENSORS, WINDOW_SIZE)
    X_va, y_va, u_va, c_va = create_windows_with_metadata(df_va, USEFUL_SENSORS, WINDOW_SIZE)

    tr_ds = build_deepchecks_dataset(X_tr, y_tr, u_tr, c_tr, USEFUL_SENSORS)
    va_ds = build_deepchecks_dataset(X_va, y_va, u_va, c_va, USEFUL_SENSORS)

    leak_res = EngineLeakageCheck().run(train_dataset=tr_ds, test_dataset=va_ds)
    assert leak_res.value["overlapping_engines"] == 0

    dist_res = TemporalFeatureDistributionCheck().run(train_dataset=tr_ds, test_dataset=va_ds)
    assert dist_res.value["num_features_checked"] == len(USEFUL_SENSORS)

    # Inject engine leakage
    u_va_leak = u_va.copy()
    u_va_leak[0] = 1
    va_leak_ds = build_deepchecks_dataset(X_va, y_va, u_va_leak, c_va, USEFUL_SENSORS)
    leak_res_bad = EngineLeakageCheck().run(train_dataset=tr_ds, test_dataset=va_leak_ds)
    assert leak_res_bad.value["overlapping_engines"] == 1


def test_html_report_generation(tmp_path):
    df_tr = _make_synthetic_df([1, 2, 3], cycles_per_unit=35, seed=1)
    df_va = _make_synthetic_df([4, 5], cycles_per_unit=35, seed=2)
    X_tr, y_tr, u_tr, c_tr = create_windows_with_metadata(df_tr, USEFUL_SENSORS, WINDOW_SIZE)
    X_va, y_va, u_va, c_va = create_windows_with_metadata(df_va, USEFUL_SENSORS, WINDOW_SIZE)

    tr_ds = build_deepchecks_dataset(X_tr, y_tr, u_tr, c_tr, USEFUL_SENSORS)
    va_ds = build_deepchecks_dataset(X_va, y_va, u_va, c_va, USEFUL_SENSORS)

    model = TimeSeriesTransformer(input_dim=len(USEFUL_SENSORS), d_model=32, n_heads=2, d_ff=64, num_layers=1)
    wrapper = TransformerDeepchecksWrapper(
        model=model,
        X_train_seq=X_tr,
        X_val_seq=X_va,
        df_train_features=tr_ds.data[tr_ds.features],
        df_val_features=va_ds.data[va_ds.features],
        device=torch.device("cpu"),
    )

    p1 = tmp_path / "integrity.html"
    p2 = tmp_path / "train_val.html"
    p3 = tmp_path / "model_eval.html"

    run_data_integrity_suite(tr_ds, p1)
    run_train_val_suite(tr_ds, va_ds, p2)
    run_model_evaluation_suite(tr_ds, va_ds, wrapper, p3)

    assert p1.exists() and p1.stat().st_size > 1000
    assert p2.exists() and p2.stat().st_size > 1000
    assert p3.exists() and p3.stat().st_size > 1000

