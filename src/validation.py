"""
Deepchecks validation module for the Aerospace RUL Transformer (NASA C-MAPSS FD001).

Adapts Deepchecks tabular suites and custom checks to 3D temporal sliding-window
sequences `(N, L, 14)` by:
  1. Preserving temporal metadata (`unit_id`, `window_end_cycle`) without exposing
     it as model features.
  2. Summarizing each `(L, 14)` window into physically meaningful per-sensor
     temporal statistics (`last`, `mean`, `std`, `delta`) instead of naively
     flattening `(N, L*14)` columns.
  3. Keeping the final test set (`test_FD001`) strictly independent—never used
     for tuning or repeated validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from deepchecks.core import CheckResult, ConditionCategory, ConditionResult
from deepchecks.tabular import Dataset, SingleDatasetCheck, Suite, TrainTestCheck
from deepchecks.tabular.suites import (
    data_integrity,
    model_evaluation,
    train_test_validation,
)
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    ALL_COLS,
    DATA_RAW_DIR,
    D_MODEL,
    DROPOUT,
    INPUT_DIM,
    MODELS_DIR,
    N_HEADS,
    NUM_LAYERS,
    RANDOM_SEED,
    ROOT_DIR,
    RUL_CAP,
    USEFUL_SENSORS,
    VAL_RATIO,
    WINDOW_SIZE,
)
from src.dataset import add_rul_target
from src.transformer import TimeSeriesTransformer

REPORTS_DIR = ROOT_DIR / "reports" / "deepchecks"


def create_windows_with_metadata(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    window_size: int = WINDOW_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create sliding windows `(N, L, F)` while preserving `unit_id` and `window_end_cycle`.
    """
    X_list, y_list, unit_list, cycle_list = [], [], [], []
    for unit_id, group in df.groupby("unit_id"):
        group = group.sort_values("time_cycles")
        data_array = group[list(feature_cols)].values
        rul_array = group["RUL"].values
        cycles_array = group["time_cycles"].values

        if len(data_array) >= window_size:
            for i in range(len(data_array) - window_size + 1):
                X_list.append(data_array[i : i + window_size])
                y_list.append(rul_array[i + window_size - 1])
                unit_list.append(int(unit_id))
                cycle_list.append(int(cycles_array[i + window_size - 1]))

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        np.array(unit_list, dtype=np.int64),
        np.array(cycle_list, dtype=np.int64),
    )


def build_temporal_dataframe(
    X: np.ndarray,
    y: np.ndarray,
    unit_ids: np.ndarray,
    end_cycles: np.ndarray,
    sensor_names: Sequence[str] = USEFUL_SENSORS,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Convert `(N, L, F)` temporal windows into a Deepchecks-compatible DataFrame
    with per-sensor temporal summaries (`last`, `mean`, `std`, `delta`) and
    preserved metadata (`unit_id`, `window_end_cycle`).
    """
    if X.ndim != 3:
        raise ValueError(f"Expected 3D array (N, L, F), got shape {X.shape}")
    if X.shape[2] != len(sensor_names):
        raise ValueError(
            f"Feature dimension mismatch: X has {X.shape[2]}, expected {len(sensor_names)}"
        )

    data: Dict[str, np.ndarray] = {
        "unit_id": np.asarray(unit_ids, dtype=np.int64),
        "window_end_cycle": np.asarray(end_cycles, dtype=np.int64),
    }

    last_vals = X[:, -1, :]
    mean_vals = X.mean(axis=1)
    std_vals = X.std(axis=1)
    delta_vals = X[:, -1, :] - X[:, 0, :]

    feature_cols: List[str] = []
    for idx, sensor in enumerate(sensor_names):
        for suffix, arr in (
            ("last", last_vals[:, idx]),
            ("mean", mean_vals[:, idx]),
            ("std", std_vals[:, idx]),
            ("delta", delta_vals[:, idx]),
        ):
            col_name = f"{sensor}_{suffix}"
            data[col_name] = arr.astype(np.float32)
            feature_cols.append(col_name)

    data["RUL"] = np.asarray(y, dtype=np.float32)
    df = pd.DataFrame(data)
    return df, feature_cols


def build_deepchecks_dataset(
    X: np.ndarray,
    y: np.ndarray,
    unit_ids: np.ndarray,
    end_cycles: np.ndarray,
    sensor_names: Sequence[str] = USEFUL_SENSORS,
) -> Dataset:
    """Wrap `(N, L, F)` temporal windows into a Deepchecks `Dataset`."""
    df, feature_cols = build_temporal_dataframe(
        X=X,
        y=y,
        unit_ids=unit_ids,
        end_cycles=end_cycles,
        sensor_names=sensor_names,
    )
    return Dataset(
        df,
        label="RUL",
        features=feature_cols,
        cat_features=[],
    )


class TransformerDeepchecksWrapper(BaseEstimator, RegressorMixin):
    """
    Scikit-learn-compatible regressor wrapper around `TimeSeriesTransformer`
    for Deepchecks `model_evaluation` on `(N, L, 14)` sequences.
    """

    def __init__(
        self,
        model: TimeSeriesTransformer,
        X_train_seq: np.ndarray,
        X_val_seq: np.ndarray,
        df_train_features: pd.DataFrame,
        df_val_features: pd.DataFrame,
        device: Optional[torch.device] = None,
        batch_size: int = 256,
    ):
        self.model = model
        self.X_train_seq = X_train_seq
        self.X_val_seq = X_val_seq
        self.df_train_features = df_train_features
        self.df_val_features = df_val_features
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self._feature_cols = list(df_train_features.columns)

        # Precompute lookup from rounded feature row to sequence index for fast, exact matching
        self._train_preds = self._predict_sequences(X_train_seq)
        self._val_preds = self._predict_sequences(X_val_seq)

    def _predict_sequences(self, X_seq: np.ndarray) -> np.ndarray:
        self.model.eval()
        preds: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_seq), self.batch_size):
                batch = torch.tensor(
                    X_seq[start : start + self.batch_size],
                    dtype=torch.float32,
                    device=self.device,
                )
                out = self.model(batch).cpu().numpy()
                preds.append(out)
        return np.concatenate(preds, axis=0)

    def fit(self, X, y=None):
        return self

    def predict(self, X) -> np.ndarray:
        if isinstance(X, np.ndarray) and X.ndim == 3:
            return self._predict_sequences(X)

        X_df = pd.DataFrame(X, columns=self._feature_cols) if not isinstance(X, pd.DataFrame) else X
        n = len(X_df)
        if n == len(self.df_train_features) and np.allclose(
            X_df[self._feature_cols].values, self.df_train_features.values, atol=1e-5
        ):
            return self._train_preds
        if n == len(self.df_val_features) and np.allclose(
            X_df[self._feature_cols].values, self.df_val_features.values, atol=1e-5
        ):
            return self._val_preds

        # Fallback: nearest-row match against combined train+val feature tables
        combined_feats = np.vstack([self.df_train_features.values, self.df_val_features.values])
        combined_preds = np.concatenate([self._train_preds, self._val_preds])
        query = X_df[self._feature_cols].values
        indices = np.argmin(
            np.linalg.norm(combined_feats[None, :, :] - query[:, None, :], axis=2),
            axis=1,
        )
        return combined_preds[indices]


# ---------------------------------------------------------------------------
# Custom Deepchecks Checks for Temporal RUL Data
# ---------------------------------------------------------------------------


class TemporalMissingValuesCheck(SingleDatasetCheck):
    """Checks for NaN/missing values across all temporal summary features and RUL."""

    def __init__(self, max_missing_ratio: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.max_missing_ratio = max_missing_ratio

    def run_logic(self, context, dataset_kind) -> CheckResult:
        dataset = context.get_data_by_kind(dataset_kind)
        df = dataset.data
        missing_ratios = df.isna().mean()
        total_missing = int(df.isna().sum().sum())
        max_ratio = float(missing_ratios.max()) if len(missing_ratios) > 0 else 0.0

        summary_df = pd.DataFrame(
            {
                "column": missing_ratios.index,
                "missing_count": df.isna().sum().values,
                "missing_ratio": missing_ratios.values,
            }
        )
        summary_df = summary_df[summary_df["missing_count"] > 0]

        passed = max_ratio <= self.max_missing_ratio
        header = (
            f"No missing values detected ({len(df)} windows)."
            if total_missing == 0
            else f"Detected {total_missing} missing values (max ratio={max_ratio:.4f})."
        )
        return CheckResult(
            value={"total_missing": total_missing, "max_missing_ratio": max_ratio},
            display=summary_df if not summary_df.empty else None,
            header=header,
        )


class TemporalInvalidValuesCheck(SingleDatasetCheck):
    """Checks for Inf/-Inf, out-of-bounds scaled values, and invalid RUL targets."""

    def __init__(self, min_scaled: float = -1.5, max_scaled: float = 1.5, rul_cap: int = RUL_CAP, **kwargs):
        super().__init__(**kwargs)
        self.min_scaled = min_scaled
        self.max_scaled = max_scaled
        self.rul_cap = rul_cap

    def run_logic(self, context, dataset_kind) -> CheckResult:
        dataset = context.get_data_by_kind(dataset_kind)
        df = dataset.data
        feature_cols = dataset.features

        feat_vals = df[feature_cols].values
        inf_count = int(np.isinf(feat_vals).sum())

        # Check last/mean values against scaled bounds (std/delta can exceed [-1, 1] slightly)
        bound_cols = [c for c in feature_cols if c.endswith("_last") or c.endswith("_mean")]
        bound_vals = df[bound_cols].values if bound_cols else feat_vals
        out_of_bounds = int(((bound_vals < self.min_scaled) | (bound_vals > self.max_scaled)).sum())

        rul_vals = df[dataset.label_name].values
        invalid_rul = int(((rul_vals < 0) | (rul_vals > self.rul_cap)).sum())

        total_invalid = inf_count + out_of_bounds + invalid_rul
        details = pd.DataFrame(
            [
                {"check": "inf_values", "count": inf_count},
                {"check": f"out_of_bounds_[{self.min_scaled},{self.max_scaled}]", "count": out_of_bounds},
                {"check": f"invalid_rul_[0,{self.rul_cap}]", "count": invalid_rul},
            ]
        )
        header = (
            "All temporal features and RUL targets are within valid bounds."
            if total_invalid == 0
            else f"Found {total_invalid} invalid values (inf={inf_count}, oob={out_of_bounds}, rul={invalid_rul})."
        )
        return CheckResult(
            value={
                "inf_count": inf_count,
                "out_of_bounds": out_of_bounds,
                "invalid_rul": invalid_rul,
                "total_invalid": total_invalid,
            },
            display=details,
            header=header,
        )


class TemporalFeatureDistributionCheck(TrainTestCheck):
    """Compares train vs. validation sensor distributions on temporal summary features."""

    def __init__(self, max_mean_shift: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.max_mean_shift = max_mean_shift

    def run_logic(self, context) -> CheckResult:
        train_df = context.train.data
        val_df = context.test.data
        last_cols = [c for c in context.train.features if c.endswith("_last")]

        rows = []
        for col in last_cols:
            tr_mean = float(train_df[col].mean())
            va_mean = float(val_df[col].mean())
            tr_std = float(train_df[col].std())
            va_std = float(val_df[col].std())
            mean_diff = abs(tr_mean - va_mean)
            rows.append(
                {
                    "feature": col,
                    "train_mean": round(tr_mean, 4),
                    "val_mean": round(va_mean, 4),
                    "abs_mean_diff": round(mean_diff, 4),
                    "train_std": round(tr_std, 4),
                    "val_std": round(va_std, 4),
                }
            )

        dist_df = pd.DataFrame(rows).sort_values("abs_mean_diff", ascending=False)
        max_shift = float(dist_df["abs_mean_diff"].max()) if not dist_df.empty else 0.0

        return CheckResult(
            value={"max_mean_shift": max_shift, "num_features_checked": len(last_cols)},
            display=dist_df.head(14),
            header=f"Max train-val last-cycle mean shift: {max_shift:.4f} (threshold={self.max_mean_shift}).",
        )


class EngineLeakageCheck(TrainTestCheck):
    """Verifies zero `unit_id` overlap between train and validation sets."""

    def run_logic(self, context) -> CheckResult:
        train_units = set(context.train.data["unit_id"].unique().tolist())
        val_units = set(context.test.data["unit_id"].unique().tolist())
        overlap = sorted(train_units.intersection(val_units))

        summary = pd.DataFrame(
            [
                {
                    "train_engines": len(train_units),
                    "val_engines": len(val_units),
                    "overlapping_engines": len(overlap),
                    "overlap_ids": str(overlap),
                }
            ]
        )
        header = (
            f"No engine-level data leakage: {len(train_units)} train engines and {len(val_units)} val engines are disjoint."
            if len(overlap) == 0
            else f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping unit_ids: {overlap}"
        )
        return CheckResult(
            value={"overlapping_engines": len(overlap), "overlap_ids": overlap},
            display=summary,
            header=header,
        )


# ---------------------------------------------------------------------------
# Suite Runners & HTML Report Generation
# ---------------------------------------------------------------------------


def run_data_integrity_suite(train_ds: Dataset, output_path: Path) -> Suite:
    suite = data_integrity()
    suite.add(TemporalMissingValuesCheck())
    suite.add(TemporalInvalidValuesCheck())
    result = suite.run(train_ds)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_as_html(str(output_path), as_widget=False)
    return result


def run_train_val_suite(train_ds: Dataset, val_ds: Dataset, output_path: Path) -> Suite:
    suite = train_test_validation()
    suite.add(TemporalFeatureDistributionCheck())
    suite.add(EngineLeakageCheck())
    result = suite.run(train_dataset=train_ds, test_dataset=val_ds)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_as_html(str(output_path), as_widget=False)
    return result


def run_model_evaluation_suite(
    train_ds: Dataset,
    val_ds: Dataset,
    model_wrapper: TransformerDeepchecksWrapper,
    output_path: Path,
) -> Suite:
    suite = model_evaluation()
    result = suite.run(train_dataset=train_ds, test_dataset=val_ds, model=model_wrapper)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_as_html(str(output_path), as_widget=False)
    return result


def load_trained_transformer(window_size: int = WINDOW_SIZE) -> Tuple[TimeSeriesTransformer, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_path = MODELS_DIR / "best_transformer_config.json"
    weights_path = MODELS_DIR / "best_transformer.pth"

    d_model, num_layers = D_MODEL, NUM_LAYERS
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        d_model = cfg.get("d_model", D_MODEL)
        num_layers = cfg.get("num_layers", NUM_LAYERS)

    model = TimeSeriesTransformer(
        input_dim=INPUT_DIM,
        d_model=d_model,
        n_heads=N_HEADS,
        d_ff=d_model * 4,
        num_layers=num_layers,
        dropout=DROPOUT,
        pooling="mean",
    ).to(device)

    if weights_path.exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, device


def run_all_validations(output_dir: Path = REPORTS_DIR) -> Dict[str, Path]:
    """
    Execute Data Integrity, Train-Validation, and Model Evaluation Deepchecks suites
    on NASA C-MAPSS FD001 (keeping `test_FD001` strictly independent).
    """
    df_train_raw = pd.read_csv(
        DATA_RAW_DIR / "train_FD001.txt", sep=r"\s+", header=None, names=ALL_COLS
    )
    df_train_raw = add_rul_target(df_train_raw, rul_cap=RUL_CAP)

    unit_ids = df_train_raw["unit_id"].unique()
    train_ids, val_ids = train_test_split(
        unit_ids, test_size=VAL_RATIO, random_state=RANDOM_SEED
    )

    df_train = df_train_raw[df_train_raw["unit_id"].isin(train_ids)].copy()
    df_val = df_train_raw[df_train_raw["unit_id"].isin(val_ids)].copy()

    scaler = MinMaxScaler(feature_range=(-1, 1))
    df_train[USEFUL_SENSORS] = scaler.fit_transform(df_train[USEFUL_SENSORS])
    df_val[USEFUL_SENSORS] = scaler.transform(df_val[USEFUL_SENSORS])

    X_train, y_train, u_train, c_train = create_windows_with_metadata(
        df_train, USEFUL_SENSORS, WINDOW_SIZE
    )
    X_val, y_val, u_val, c_val = create_windows_with_metadata(
        df_val, USEFUL_SENSORS, WINDOW_SIZE
    )

    train_ds = build_deepchecks_dataset(X_train, y_train, u_train, c_train, USEFUL_SENSORS)
    val_ds = build_deepchecks_dataset(X_val, y_val, u_val, c_val, USEFUL_SENSORS)

    model, device = load_trained_transformer(WINDOW_SIZE)
    wrapper = TransformerDeepchecksWrapper(
        model=model,
        X_train_seq=X_train,
        X_val_seq=X_val,
        df_train_features=train_ds.data[train_ds.features],
        df_val_features=val_ds.data[val_ds.features],
        device=device,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    integrity_path = output_dir / "data_integrity_report.html"
    train_val_path = output_dir / "train_val_validation_report.html"
    model_eval_path = output_dir / "model_evaluation_report.html"

    run_data_integrity_suite(train_ds, integrity_path)
    run_train_val_suite(train_ds, val_ds, train_val_path)
    run_model_evaluation_suite(train_ds, val_ds, wrapper, model_eval_path)

    return {
        "data_integrity": integrity_path,
        "train_val_validation": train_val_path,
        "model_evaluation": model_eval_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Deepchecks validation suites for Aerospace RUL Transformer.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORTS_DIR,
        help="Directory where HTML validation reports will be saved.",
    )
    args = parser.parse_args()
    reports = run_all_validations(output_dir=args.output_dir)
    for name, path in reports.items():
        print(f"[Deepchecks] {name} report saved to: {path}")


if __name__ == "__main__":
    main()

