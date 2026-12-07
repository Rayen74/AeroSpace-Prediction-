import platform
import mlflow
import numpy as np
import torch

from src.config import INPUT_DIM, ROOT_DIR, RUL_CAP, VAL_RATIO

MLFLOW_EXPERIMENT_NAME = "Aerospace-RUL-FD001"
MLFLOW_DB_PATH = ROOT_DIR / "mlflow.db"


def configure_mlflow(
    tracking_uri: str | None = None,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
):
    """Configure local MLflow tracking URI (SQLite) and active experiment."""
    if tracking_uri is None:
        tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def get_reproducibility_tags(model_family: str) -> dict[str, str]:
    """Return standard dataset and environment tags for reproducibility."""
    return {
        "model_family": model_family,
        "dataset": "NASA-CMAPSS-FD001",
        "rul_cap": str(RUL_CAP),
        "val_ratio": str(VAL_RATIO),
        "num_sensors": str(INPUT_DIM),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "mlflow_version": mlflow.__version__,
    }
