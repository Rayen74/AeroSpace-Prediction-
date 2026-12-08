import pytest
import mlflow
from mlflow.tracking import MlflowClient

from src.mlflow_utils import MLFLOW_EXPERIMENT_NAME, configure_mlflow, get_reproducibility_tags
from src.train import train_single_config

pytestmark = pytest.mark.mlops


def test_configure_mlflow_and_tags(tmp_path):
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    configured_uri = configure_mlflow(tracking_uri=tracking_uri)

    assert configured_uri == tracking_uri
    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    assert exp is not None

    tags = get_reproducibility_tags("transformer")
    assert tags["model_family"] == "transformer"
    assert tags["dataset"] == "NASA-CMAPSS-FD001"


def test_train_single_config_logs_mlflow_run(tmp_path, monkeypatch):
    db_path = tmp_path / "mlflow.db"
    monkeypatch.setattr("src.mlflow_utils.MLFLOW_DB_PATH", db_path)

    weights_path = tmp_path / "temp_transformer.pth"
    res = train_single_config(
        window_size=30,
        d_model=64,
        num_layers=2,
        epochs=1,
        patience=1,
        save_path=weights_path,
    )

    assert "run_id" in res
    client = MlflowClient(tracking_uri=f"sqlite:///{db_path.as_posix()}")
    run = client.get_run(res["run_id"])

    assert run.info.run_name == "Transformer_L30_d64_N2"
    assert run.data.params["window_size"] == "30"
    assert run.data.params["d_model"] == "64"
    assert run.data.params["num_layers"] == "2"
    assert "best_val_rmse" in run.data.metrics
    assert "train_rmse" in run.data.metrics
    assert "val_rmse" in run.data.metrics

    artifacts = {a.path for a in client.list_artifacts(res["run_id"])}
    assert "model_config.json" in artifacts
    assert "training_history.json" in artifacts
    assert "weights" in artifacts
